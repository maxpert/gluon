//! Reads pin the current version without a mutex. Behavioural tests of the
//! read path under a concurrent writer that forces flushes and compactions.
//!
//! - **Readers never go back**
//!   (`readers_see_every_acked_write_and_never_go_back`): one writer and 8
//!   readers using `get`, `multi_get` and `scan`. Every read sees every write
//!   acknowledged before it began, and no reader ever sees an older state
//!   than one it has already seen.
//! - **Snapshots repeat** (`snapshots_repeat_while_compactions_run`):
//!   snapshots are taken and dropped while compactions run. A snapshot sees
//!   every write acknowledged before `snapshot()` was called, and reading
//!   again at a live snapshot (`get_at`, `scan_at`) gives an identical
//!   result. The writer waits on the snapshot threads at two points, so that
//!   each one rereads a snapshot 50+ writes after taking it, whatever the
//!   scheduling.
//! - **New snapshots see acknowledged writes**
//!   (`new_snapshots_see_acked_writes_under_compaction`): only short-lived
//!   snapshots, so most compactions see none live and drop every shadowed
//!   version. A snapshot that reads the visible seq outside the snapshot-list
//!   lock can then register too late and miss a version. That race needs the
//!   thread to be descheduled between two instructions, so this test catches
//!   it only some of the time (about half the runs in local trials). It never
//!   fails on correct code.
//!
//! A read path that pinned under a mutex would pass these tests too;
//! `tests/pin_nolock.rs` checks that it takes none.
//!
//! # The model
//!
//! The writer follows a fixed schedule built from the seed: write `i`
//! (1-based) puts or deletes key `key_of[i]`, and writes are grouped into
//! batches, each one `Db::write`. The state after the first `s` writes is a
//! pure function of `s`, so a read is checked by finding a *commit point*
//! `s` (0 or the end of a batch) whose state matches every key the read
//! observed:
//!
//! - `lo = max(acked before the read, the reader's floor)`: every write
//!   acknowledged before the read began, and nothing older than what this
//!   reader already saw (the floor is the smallest commit point consistent
//!   with its previous read).
//! - `hi = the end of the batch in flight when the read ended`: the read may
//!   see a write that is published but not yet acknowledged, never later.
//!
//! A read with no consistent commit point in `[lo, hi]` fails. This also
//! catches torn batches and mixed states across keys.
//!
//! # Knobs
//!
//! - `GLUON_PIN_SEEDS` (default 2), or `GLUON_PIN_SEED=n` to rerun one
//!   schedule. Thread interleavings are not replayable; the schedule and
//!   every reader's choices are.
//! - `GLUON_PIN_WRITES`: writes per seed (default 20,000 in release, 2,000
//!   in debug).
//! - `GLUON_PIN_READERS`: reader threads (default 8; the snapshot test uses
//!   at most 6).
//! - `GLUON_PIN_QUICK_SNAPSHOTTERS`: threads in the new-snapshots test
//!   (default 4).
//!
//! Every failure names its seed, reader and the read that failed.

use std::collections::{HashMap, VecDeque};
use std::env;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Options, Snapshot, WriteBatch};

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;
/// What a read showed: (key index, value or absent).
type Obs = Vec<(usize, Option<Vec<u8>>)>;

// ---------------------------------------------------------------------------
// Knobs

fn env_u64(name: &str) -> Option<u64> {
    env::var(name).ok().map(|s| {
        s.trim()
            .parse::<u64>()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

fn seeds() -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_PIN_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_PIN_SEEDS").unwrap_or(2)).collect()
}

fn writes() -> u64 {
    env_u64("GLUON_PIN_WRITES").unwrap_or(if cfg!(debug_assertions) {
        2_000
    } else {
        20_000
    })
}

fn readers() -> usize {
    env_u64("GLUON_PIN_READERS").unwrap_or(8) as usize
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

/// Runs `f` for every seed; a failure names the seed and how to rerun it.
fn for_each_seed(test: &str, f: impl Fn(u64)) {
    for seed in seeds() {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            panic!(
                "{test}: seed {seed} failed (rerun with GLUON_PIN_SEED={seed}): {}",
                panic_text(&*p)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Options

/// Small sizes (as in `tests/engine.rs`), so that flush, WAL rollover and
/// compaction happen every few dozen writes.
fn small() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 2048;
        o.wal_segment_bytes = 4096;
        o.block_bytes = 256;
        o.table_bytes = 2048;
        o.l0_compaction_trigger = 2;
        o.level_base_bytes = 8192;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o
    }
}

/// Smaller still: a flush every few writes and a compaction after every
/// flush, so shadowed versions are dropped all the time unless a snapshot
/// keeps them.
fn churn() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 512;
        o.wal_segment_bytes = 2048;
        o.block_bytes = 128;
        o.table_bytes = 1024;
        o.l0_compaction_trigger = 1;
        o.level_base_bytes = 4096;
        o.level_multiplier = 2;
        o.sync_writes = false;
        o
    }
}

// ---------------------------------------------------------------------------
// The schedule and its model

/// Number of distinct keys.
const K: usize = 64;

fn key_bytes(k: usize) -> Vec<u8> {
    match k {
        0 => Vec::new(),
        _ if k % 16 == 15 => vec![0xFF; 1 + k / 16],
        _ if k % 16 == 7 => {
            let mut v = vec![0xAB; 40];
            v.push(k as u8);
            v
        }
        _ => format!("k{k:03}").into_bytes(),
    }
}

/// The value of write `i`: its index, then `i % 32` filler bytes.
fn value(i: u64) -> Vec<u8> {
    let mut v = i.to_le_bytes().to_vec();
    v.resize(8 + (i % 32) as usize, i as u8);
    v
}

struct Schedule {
    n: u64,
    /// Indexed by write (index 0 unused).
    key_of: Vec<usize>,
    del: Vec<bool>,
    /// Write indexes per key, ascending.
    per_key: Vec<Vec<u64>>,
    /// Batches as `(first, last)` write indexes.
    batches: Vec<(u64, u64)>,
    /// Commit points, ascending: 0 and the last write of every batch.
    commits: Vec<u64>,
    keys: Vec<Vec<u8>>,
    by_bytes: HashMap<Vec<u8>, usize>,
    /// Key indexes in key order.
    sorted: Vec<usize>,
}

impl Schedule {
    fn new(seed: u64, n: u64) -> Schedule {
        let mut rng = SimRng::new(seed ^ 0x5EED_F2F2);
        let mut key_of = vec![usize::MAX];
        let mut del = vec![false];
        let mut per_key = vec![Vec::new(); K];
        for i in 1..=n {
            // Skewed: half the writes go to 8 hot keys, so versions shadow
            // each other across flushes and compaction drops them.
            let k = if rng.chance(1, 2) {
                rng.below(8) as usize * 8
            } else {
                rng.below(K as u64) as usize
            };
            key_of.push(k);
            del.push(rng.chance(1, 8));
            per_key[k].push(i);
        }
        let mut batches = Vec::new();
        let mut commits = vec![0];
        let mut first = 1;
        while first <= n {
            let last = (first + rng.below(4)).min(n);
            batches.push((first, last));
            commits.push(last);
            first = last + 1;
        }
        let keys: Vec<Vec<u8>> = (0..K).map(key_bytes).collect();
        let by_bytes = keys.iter().cloned().zip(0..).collect();
        let mut sorted: Vec<usize> = (0..K).collect();
        sorted.sort_by(|&a, &b| keys[a].cmp(&keys[b]));
        Schedule {
            n,
            key_of,
            del,
            per_key,
            batches,
            commits,
            keys,
            by_bytes,
            sorted,
        }
    }

    fn batch(&self, (first, last): (u64, u64)) -> WriteBatch {
        let mut b = WriteBatch::new();
        for i in first..=last {
            let key = &self.keys[self.key_of[i as usize]];
            if self.del[i as usize] {
                b.delete(key);
            } else {
                b.put(key, &value(i));
            }
        }
        b
    }

    /// The write that key `k` holds after the first `s` writes, if live.
    fn state(&self, k: usize, s: u64) -> Option<u64> {
        let w = &self.per_key[k];
        let p = w.partition_point(|&i| i <= s);
        let i = *w.get(p.checked_sub(1)?)?;
        (!self.del[i as usize]).then_some(i)
    }

    /// The smallest commit point at or after `s`.
    fn commit_at_or_after(&self, s: u64) -> u64 {
        let p = self.commits.partition_point(|&c| c < s);
        self.commits.get(p).copied().unwrap_or(self.n)
    }

    /// The write that `v` is a value of, for key `k`.
    fn decode(&self, k: usize, v: &[u8]) -> Result<u64, String> {
        let bad = || format!("key {k}: value {v:02x?} was never written to it");
        let i = u64::from_le_bytes(v.get(..8).ok_or_else(bad)?.try_into().unwrap());
        if i == 0 || i > self.n {
            return Err(bad());
        }
        let ok = self.key_of[i as usize] == k && !self.del[i as usize] && v == value(i);
        if ok { Ok(i) } else { Err(bad()) }
    }

    /// The smallest commit point in `[lo, hi]` whose state matches `obs`
    /// (key, observed value) for every key.
    fn check(&self, obs: &[(usize, Option<Vec<u8>>)], lo: u64, hi: u64) -> Result<u64, String> {
        let mut seen = Vec::with_capacity(obs.len());
        let (mut l, mut h) = (lo, hi);
        for (k, v) in obs {
            let i = match v {
                Some(v) => {
                    let i = self.decode(*k, v)?;
                    // Key k holds write i from i until its next write.
                    let w = &self.per_key[*k];
                    let p = w.partition_point(|&x| x <= i);
                    l = l.max(i);
                    h = h.min(w.get(p).map_or(u64::MAX, |&nx| nx - 1));
                    Some(i)
                }
                None => None,
            };
            seen.push((*k, i));
        }
        if l <= h {
            let start = self.commits.partition_point(|&c| c < l);
            for &s in self.commits[start..].iter().take_while(|&&c| c <= h) {
                if seen.iter().all(|&(k, i)| self.state(k, s) == i) {
                    return Ok(s);
                }
            }
        }
        let expect_lo: Vec<(usize, Option<u64>)> =
            seen.iter().map(|&(k, _)| (k, self.state(k, lo))).collect();
        Err(format!(
            "no commit point in [{lo}, {hi}] matches the read.\n  observed (key, write): \
             {seen:?}\n  state at {lo}: {expect_lo:?}"
        ))
    }

    /// The keys a scan covers, in key order: `start <= key < end`.
    fn in_range(&self, start: &[u8], end: Option<&[u8]>) -> Vec<usize> {
        self.sorted
            .iter()
            .copied()
            .filter(|&k| {
                let key = self.keys[k].as_slice();
                key >= start && end.is_none_or(|e| key < e)
            })
            .collect()
    }

    /// Turns a scan result into observations: every key in range is
    /// observed (absent means `None`), except past the last pair of a
    /// result cut short by `limit`.
    fn scan_obs(
        &self,
        start: &[u8],
        end: Option<&[u8]>,
        limit: usize,
        got: &Pairs,
    ) -> Result<Obs, String> {
        for w in got.windows(2) {
            if w[0].0 >= w[1].0 {
                return Err(format!(
                    "scan out of order: {:02x?} then {:02x?}",
                    w[0].0, w[1].0
                ));
            }
        }
        if got.len() > limit {
            return Err(format!("scan returned {} pairs, limit {limit}", got.len()));
        }
        let mut map = HashMap::new();
        for (key, v) in got {
            let k = *self
                .by_bytes
                .get(key)
                .ok_or_else(|| format!("scan returned a key never written: {key:02x?}"))?;
            if key.as_slice() < start || end.is_some_and(|e| key.as_slice() >= e) {
                return Err(format!("scan returned {key:02x?}, outside the range"));
            }
            map.insert(k, v.clone());
        }
        let cut = (got.len() == limit).then(|| got.last().map(|p| p.0.clone()));
        Ok(self
            .in_range(start, end)
            .into_iter()
            .filter(|&k| match &cut {
                None => true,
                Some(None) => false,
                Some(Some(last)) => self.keys[k] <= *last,
            })
            .map(|k| (k, map.get(&k).cloned()))
            .collect())
    }

    /// What a scan over the state seen as `full` (one entry per key) gives.
    fn scan_of(
        &self,
        full: &[Option<Vec<u8>>],
        start: &[u8],
        end: Option<&[u8]>,
        limit: usize,
    ) -> Pairs {
        self.in_range(start, end)
            .into_iter()
            .filter_map(|k| full[k].clone().map(|v| (self.keys[k].clone(), v)))
            .take(limit)
            .collect()
    }

    /// A random scan range and limit.
    fn random_scan(&self, rng: &mut SimRng) -> (Vec<u8>, Option<Vec<u8>>, usize) {
        let start = match rng.below(4) {
            0 => Vec::new(),
            1 => vec![0xFF; 1 + rng.below(4) as usize],
            _ => self.keys[rng.below(K as u64) as usize].clone(),
        };
        let end = match rng.below(3) {
            0 => None,
            1 => Some(vec![0xFF; 1 + rng.below(5) as usize]),
            _ => Some(self.keys[rng.below(K as u64) as usize].clone()),
        };
        let limit = if rng.chance(1, 2) {
            usize::MAX
        } else {
            1 + rng.below(K as u64) as usize
        };
        (start, end, limit)
    }
}

// ---------------------------------------------------------------------------
// The harness

struct Shared {
    seed: u64,
    sched: Schedule,
    db: Db,
    /// The last write whose `Db::write` returned `Ok`.
    acked: AtomicU64,
    done: AtomicBool,
    failed: Mutex<Option<String>>,
    /// Snapshot threads yet to take their anchor (see `snapshotter`). The
    /// writer waits for 0 once a quarter of the schedule is acked. 0 unless
    /// a test sets it.
    anchors_untaken: AtomicUsize,
    /// Snapshot threads yet to reread their anchor late. The writer waits
    /// for 0 before its last batch. 0 unless a test sets it.
    anchors_unread: AtomicUsize,
}

impl Shared {
    fn new(seed: u64, opts: Options) -> Arc<Shared> {
        let fs = SimFs::new();
        let db = Db::open(Arc::new(fs), Path::new("/db"), opts)
            .unwrap_or_else(|e| panic!("seed {seed}: open: {e}"));
        Arc::new(Shared {
            seed,
            sched: Schedule::new(seed, writes()),
            db,
            acked: AtomicU64::new(0),
            done: AtomicBool::new(false),
            failed: Mutex::new(None),
            anchors_untaken: AtomicUsize::new(0),
            anchors_unread: AtomicUsize::new(0),
        })
    }

    /// Waits until `n` is 0 or some thread has failed.
    fn wait_for_zero(&self, n: &AtomicUsize) {
        while n.load(Ordering::Acquire) > 0 && self.failed.lock().unwrap().is_none() {
            thread::yield_now();
        }
    }

    fn acked(&self) -> u64 {
        self.acked.load(Ordering::Acquire)
    }

    fn stopped(&self) -> bool {
        self.done.load(Ordering::Acquire) || self.failed.lock().unwrap().is_some()
    }

    fn fail(&self, who: &str, msg: String) {
        let mut f = self.failed.lock().unwrap();
        if f.is_none() {
            *f = Some(format!("seed {}: {who}: {msg}", self.seed));
        }
    }

    /// The writer: every batch of the schedule in order, with an explicit
    /// flush or compaction every so often on top of the ones the small
    /// options trigger. Waits for `anchors_untaken` once a quarter of the
    /// schedule is acked, and for `anchors_unread` before the last batch.
    fn write_all(&self) {
        let mut rng = SimRng::new(self.seed ^ 0xF1F1);
        let quarter = self.sched.n / 4;
        let final_batch = self.sched.batches.len().saturating_sub(1);
        let mut anchors_waited = false;
        for (b, &(first, last)) in self.sched.batches.iter().enumerate() {
            if b == final_batch {
                self.wait_for_zero(&self.anchors_unread);
            }
            if self.failed.lock().unwrap().is_some() {
                break;
            }
            if let Err(e) = self.db.write(&self.sched.batch((first, last)), false) {
                self.fail("writer", format!("write of {first}..={last}: {e}"));
                break;
            }
            self.acked.store(last, Ordering::Release);
            if !anchors_waited && last >= quarter {
                anchors_waited = true;
                self.wait_for_zero(&self.anchors_untaken);
            }
            if b % 97 == 96 {
                let r = if rng.chance(1, 2) {
                    self.db.flush()
                } else {
                    self.db.compact()
                };
                if let Err(e) = r {
                    self.fail("writer", format!("flush/compact after {last}: {e}"));
                    break;
                }
            }
        }
        self.done.store(true, Ordering::Release);
    }

    /// Finishes a test: joins every thread and fails with the first error.
    fn finish(&self, handles: Vec<thread::JoinHandle<()>>) {
        let mut panics = Vec::new();
        for h in handles {
            if let Err(p) = h.join() {
                panics.push(panic_text(&*p));
            }
        }
        if let Some(f) = self.failed.lock().unwrap().take() {
            panic!("{f}");
        }
        assert!(
            panics.is_empty(),
            "seed {}: a thread panicked: {panics:?}",
            self.seed
        );
    }
}

/// The window a read must fall in, from the acked counter sampled before
/// it and after it.
fn window(sh: &Shared, floor: u64, before: u64, after: u64) -> (u64, u64) {
    let lo = before.max(floor);
    let hi = sh
        .sched
        .commit_at_or_after(after.saturating_add(1).min(sh.sched.n));
    (lo, hi)
}

// ---------------------------------------------------------------------------
// Readers never go back

/// One read by reader `r`; returns its observations, or an error.
fn one_read(sh: &Shared, rng: &mut SimRng) -> Result<(String, Obs), String> {
    let db = &sh.db;
    let sched = &sh.sched;
    match rng.below(3) {
        0 => {
            let k = rng.below(K as u64) as usize;
            let got = db.get(&sched.keys[k]).map_err(|e| format!("get: {e}"))?;
            Ok((format!("get key {k}"), vec![(k, got)]))
        }
        1 => {
            let n = 1 + rng.below(16) as usize;
            let ks: Vec<usize> = (0..n).map(|_| rng.below(K as u64) as usize).collect();
            let keys: Vec<&[u8]> = ks.iter().map(|&k| sched.keys[k].as_slice()).collect();
            let got = db.multi_get(&keys).map_err(|e| format!("multi_get: {e}"))?;
            if got.len() != ks.len() {
                return Err(format!("multi_get of {} keys gave {}", ks.len(), got.len()));
            }
            Ok((
                format!("multi_get keys {ks:?}"),
                ks.into_iter().zip(got).collect(),
            ))
        }
        _ => {
            let (start, end, limit) = sched.random_scan(rng);
            let got = db
                .scan(&start, end.as_deref(), limit)
                .map_err(|e| format!("scan: {e}"))?;
            let what = format!("scan {start:02x?}..{end:02x?} limit {limit}");
            let obs = sched
                .scan_obs(&start, end.as_deref(), limit, &got)
                .map_err(|e| format!("{what}: {e}"))?;
            Ok((what, obs))
        }
    }
}

fn reader(sh: &Shared, r: usize) {
    let mut rng = SimRng::new(sh.seed.wrapping_mul(1000).wrapping_add(r as u64));
    let who = format!("reader {r}");
    let mut floor = 0;
    let mut reads = 0u64;
    loop {
        // After the writer is done, one last read must see everything.
        let last = sh.stopped();
        let before = sh.acked();
        let res = one_read(sh, &mut rng);
        let after = sh.acked();
        let (lo, hi) = window(sh, floor, before, after);
        let checked = res.and_then(|(what, obs)| {
            sh.sched
                .check(&obs, lo, hi)
                .map_err(|e| format!("read #{reads} ({what}), acked {before} before, {after} after, floor {floor}: {e}"))
        });
        match checked {
            Ok(s) => floor = floor.max(s),
            Err(e) => {
                sh.fail(&who, e);
                return;
            }
        }
        reads += 1;
        if last {
            break;
        }
    }
    assert!(reads > 0);
}

#[test]
fn readers_see_every_acked_write_and_never_go_back() {
    for_each_seed("readers_see_every_acked_write_and_never_go_back", |seed| {
        let sh = Shared::new(seed, small());
        let mut handles = Vec::new();
        for r in 0..readers() {
            let sh = Arc::clone(&sh);
            handles.push(thread::spawn(move || reader(&sh, r)));
        }
        let w = Arc::clone(&sh);
        handles.push(thread::spawn(move || w.write_all()));
        sh.finish(handles);

        // Quiesced: the full state equals the model's final state.
        let n = sh.sched.n;
        let all = sh.db.scan(b"", None, usize::MAX).unwrap();
        let obs = sh.sched.scan_obs(b"", None, usize::MAX, &all).unwrap();
        sh.sched
            .check(&obs, n, n)
            .unwrap_or_else(|e| panic!("seed {seed}: final scan: {e}"));
    });
}

// ---------------------------------------------------------------------------
// Snapshots repeat

struct Held {
    snap: Snapshot,
    /// What the snapshot showed when taken: one entry per key.
    full: Vec<Option<Vec<u8>>>,
    /// Acked writes when it was taken.
    taken_at: u64,
    /// The thread's first snapshot (see `snapshotter`).
    anchor: bool,
}

/// Reads every key at `snap`, with both `scan_at` and `get_at`, which must
/// agree.
fn read_full(sh: &Shared, snap: &Snapshot) -> Result<Vec<Option<Vec<u8>>>, String> {
    let sched = &sh.sched;
    let all = sh
        .db
        .scan_at(snap, b"", None, usize::MAX)
        .map_err(|e| format!("scan_at: {e}"))?;
    let obs = sched.scan_obs(b"", None, usize::MAX, &all)?;
    let mut full = vec![None; K];
    for (k, v) in obs {
        full[k] = v;
    }
    for (k, want) in full.iter().enumerate() {
        let got = sh
            .db
            .get_at(snap, &sched.keys[k])
            .map_err(|e| format!("get_at: {e}"))?;
        if got != *want {
            return Err(format!(
                "get_at key {k} gave {got:02x?}, scan_at at the same snapshot {want:02x?}"
            ));
        }
    }
    Ok(full)
}

/// Rereads a live snapshot, by `get_at` or a random `scan_at`; returns the
/// difference from its first read, if any.
fn reread(sh: &Shared, h: &Held, rng: &mut SimRng) -> Result<(), String> {
    let sched = &sh.sched;
    if rng.chance(1, 2) {
        let k = rng.below(K as u64) as usize;
        let got = sh
            .db
            .get_at(&h.snap, &sched.keys[k])
            .map_err(|e| format!("get_at: {e}"))?;
        if got != h.full[k] {
            return Err(format!(
                "get_at key {k}: first read {:02x?}, now {got:02x?}",
                h.full[k]
            ));
        }
    } else {
        let (start, end, limit) = sched.random_scan(rng);
        let got = sh
            .db
            .scan_at(&h.snap, &start, end.as_deref(), limit)
            .map_err(|e| format!("scan_at: {e}"))?;
        let want = sched.scan_of(&h.full, &start, end.as_deref(), limit);
        if got != want {
            return Err(format!(
                "scan_at {start:02x?}..{end:02x?} limit {limit}: first read {want:02x?}, now {got:02x?}"
            ));
        }
    }
    Ok(())
}

/// A reread at least this many writes after its snapshot was taken is
/// *late*: it reads across flushes and compactions.
const LATE: u64 = 50;

/// Snapshot thread `r`: holds up to 4 snapshots, taking, rereading and
/// dropping them at random. Returns how many rereads were late.
///
/// Its first snapshot is its *anchor*: it is not dropped until it has been
/// read again in full once the writer is `LATE` writes past it. With
/// `Shared::write_all` waiting for every anchor to be taken (a quarter of
/// the way in) and for every anchor reread (before its last batch), each
/// snapshot thread makes at least one late reread while the writer, and
/// with it flushes and compactions, still runs, however the threads are
/// scheduled.
fn snapshotter(sh: &Shared, r: usize) -> u64 {
    let mut rng = SimRng::new(sh.seed.wrapping_mul(1000).wrapping_add(500 + r as u64));
    let who = format!("snapshot thread {r}");
    let mut live: VecDeque<Held> = VecDeque::new();
    let mut floor = 0;
    let mut late_rereads = 0;
    let mut ops = 0u64;
    let mut anchored = false;
    let mut anchor_due = true;
    let res = (|| -> Result<(), String> {
        loop {
            let last = sh.stopped();
            if anchor_due && let Some(h) = live.iter().find(|h| h.anchor) {
                let now = sh.acked();
                if now >= h.taken_at + LATE {
                    let again = read_full(sh, &h.snap).map_err(|e| {
                        format!(
                            "op #{ops}: reread of the anchor taken at acked {} (now {now}): {e}",
                            h.taken_at
                        )
                    })?;
                    if again != h.full {
                        return Err(format!(
                            "op #{ops}: the anchor taken at acked {} changed by acked {now}",
                            h.taken_at
                        ));
                    }
                    late_rereads += 1;
                    anchor_due = false;
                    sh.anchors_unread.fetch_sub(1, Ordering::AcqRel);
                }
            }
            if live.len() < 4 && (live.is_empty() || rng.chance(1, 3)) || last {
                // Take: must see every acked write, and nothing older than
                // what this thread saw before.
                let before = sh.acked();
                let snap = sh.db.snapshot();
                let after = sh.acked();
                let (lo, hi) = window(sh, floor, before, after);
                let full = read_full(sh, &snap)
                    .map_err(|e| format!("op #{ops}: first read of a new snapshot: {e}"))?;
                let obs: Obs = full.iter().cloned().enumerate().collect();
                let s = sh.sched.check(&obs, lo, hi).map_err(|e| {
                    format!(
                        "op #{ops}: new snapshot (acked {before} before snapshot(), {after} \
                         after, floor {floor}): {e}"
                    )
                })?;
                floor = floor.max(s);
                live.push_back(Held {
                    snap,
                    full,
                    taken_at: before,
                    anchor: !anchored,
                });
                if !anchored {
                    anchored = true;
                    sh.anchors_untaken.fetch_sub(1, Ordering::AcqRel);
                }
            } else {
                let drop_it = rng.chance(1, 4);
                let i = rng.below(live.len() as u64) as usize;
                let h = &live[i];
                if drop_it && !(h.anchor && anchor_due) {
                    drop(live.remove(i));
                } else {
                    let now = sh.acked();
                    reread(sh, h, &mut rng).map_err(|e| {
                        format!(
                            "op #{ops}: reread of a snapshot taken at acked {} (now {now}): {e}",
                            h.taken_at
                        )
                    })?;
                    if now >= h.taken_at + LATE {
                        late_rereads += 1;
                    }
                }
            }
            ops += 1;
            if last {
                break;
            }
        }
        // Every live snapshot still reads as it did, after the writer is done.
        for h in &live {
            let again = read_full(sh, &h.snap)
                .map_err(|e| format!("final read of a snapshot taken at {}: {e}", h.taken_at))?;
            if again != h.full {
                return Err(format!(
                    "snapshot taken at acked {} changed by the end",
                    h.taken_at
                ));
            }
        }
        Ok(())
    })();
    if let Err(e) = res {
        sh.fail(&who, e);
    }
    late_rereads
}

fn quick_snapshotters() -> usize {
    env_u64("GLUON_PIN_QUICK_SNAPSHOTTERS").unwrap_or(4) as usize
}

/// A tight loop: take a snapshot, read one hot key at it twice, drop it. The
/// read must see every write acknowledged before `snapshot()` was called.
/// Most of this loop's time is inside `snapshot()`, so it is the thread most
/// likely to be descheduled between reading the visible seq and registering
/// the snapshot, which is the race this test looks for.
fn quick_snapshotter(sh: &Shared, r: usize) {
    let mut rng = SimRng::new(sh.seed.wrapping_mul(1000).wrapping_add(900 + r as u64));
    let who = format!("quick snapshot thread {r}");
    let mut floor = 0;
    let mut ops = 0u64;
    loop {
        let last = sh.stopped();
        let k = rng.below(8) as usize * 8;
        let before = sh.acked();
        let snap = sh.db.snapshot();
        let after = sh.acked();
        let (lo, hi) = window(sh, floor, before, after);
        let res = (|| {
            let got = sh
                .db
                .get_at(&snap, &sh.sched.keys[k])
                .map_err(|e| format!("get_at: {e}"))?;
            let s = sh.sched.check(&[(k, got.clone())], lo, hi)?;
            let again = sh
                .db
                .get_at(&snap, &sh.sched.keys[k])
                .map_err(|e| format!("get_at: {e}"))?;
            if again != got {
                return Err(format!("reread gave {again:02x?}, first read {got:02x?}"));
            }
            Ok(s)
        })();
        match res {
            Ok(s) => floor = floor.max(s),
            Err(e) => {
                sh.fail(
                    &who,
                    format!(
                        "op #{ops}: key {k} at a new snapshot (acked {before} before \
                         snapshot(), {after} after, floor {floor}): {e}"
                    ),
                );
                return;
            }
        }
        drop(snap);
        ops += 1;
        if last {
            return;
        }
    }
}

#[test]
fn snapshots_repeat_while_compactions_run() {
    // An anchor taken by the quarter mark must be reread `LATE` writes on,
    // before the last batch.
    assert!(
        writes() >= 4 * LATE,
        "GLUON_PIN_WRITES must be at least {} for this test",
        4 * LATE
    );
    for_each_seed("snapshots_repeat_while_compactions_run", |seed| {
        let sh = Shared::new(seed, churn());
        let threads = readers().clamp(1, 6);
        sh.anchors_untaken.store(threads, Ordering::Release);
        sh.anchors_unread.store(threads, Ordering::Release);
        let late = Arc::new(AtomicU64::new(0));
        let mut handles = Vec::new();
        for r in 0..threads {
            let sh = Arc::clone(&sh);
            let late = Arc::clone(&late);
            handles.push(thread::spawn(move || {
                // A panic stops the writer's waits for this thread.
                match catch_unwind(AssertUnwindSafe(|| snapshotter(&sh, r))) {
                    Ok(n) => {
                        late.fetch_add(n, Ordering::Relaxed);
                    }
                    Err(p) => {
                        sh.fail(
                            &format!("snapshot thread {r}"),
                            format!("panicked: {}", panic_text(&*p)),
                        );
                        resume_unwind(p);
                    }
                }
            }));
        }
        let w = Arc::clone(&sh);
        handles.push(thread::spawn(move || w.write_all()));
        sh.finish(handles);
        // The test must have exercised rereads across compactions: every
        // snapshot thread rereads its anchor late.
        let late = late.load(Ordering::Relaxed);
        assert!(
            late >= threads as u64,
            "seed {seed}: {late} rereads {LATE}+ writes after their snapshot was taken, \
             want at least one per snapshot thread ({threads})"
        );
    });
}

/// `snapshot()` is atomic with respect to compaction. Only short lived
/// snapshots run here, so that most compactions see no live snapshot and drop
/// every shadowed version: a snapshot whose seq is read before a compaction
/// but registered after it would miss a version it should see.
#[test]
fn new_snapshots_see_acked_writes_under_compaction() {
    for_each_seed("new_snapshots_see_acked_writes_under_compaction", |seed| {
        let sh = Shared::new(seed, churn());
        let mut handles = Vec::new();
        for r in 0..quick_snapshotters().max(1) {
            let sh = Arc::clone(&sh);
            handles.push(thread::spawn(move || quick_snapshotter(&sh, r)));
        }
        let w = Arc::clone(&sh);
        handles.push(thread::spawn(move || w.write_all()));
        sh.finish(handles);
    });
}
