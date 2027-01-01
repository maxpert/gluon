//! A model differential over every background mode, with snapshots held across
//! flushes, compactions and reopens.
//!
//! # What is checked
//!
//! Random puts, deletes and batches, mostly over a few hot keys, with
//! snapshots taken and released at random points, flushes (by size and by
//! `flush()`), compactions (`compact()`) and reopens. After every flush,
//! compaction and reopen, and every few other ops:
//!
//! - every live snapshot reads exactly the model at its seq (`get_at` of
//!   every key of the universe, a full `scan_at`);
//! - the latest view (`get`, `scan`) is the model's newest.
//!
//! Snapshots do not survive a reopen: they are released before it, and
//! new ones are taken after.
//!
//! Every new L0 table is also read back and checked against the drop rule
//! (`flush_drop_util::expected`) over the versions its memtable held
//! (seqs from the previous flushed table's `max_seq`, exclusive, to its
//! own, inclusive; memtables are flushed in seal order and seqs are
//! contiguous):
//!
//! - `Inline` and `Manual`: exactly, at `oldest` = the oldest live
//!   snapshot, or `visible`, when the flush ran. Both are deterministic:
//!   no other thread takes snapshots or writes.
//! - `Threads`: the flush runs on a worker at an unknown moment between
//!   the seal and the op after which the table is seen, so `oldest` is
//!   bounded: at least the oldest snapshot live throughout that window
//!   (else the newest), at most the oldest live at any point in it. The
//!   table must hold every version the upper bound requires, and nothing
//!   the lower bound drops. Concurrent readers run `get` and `scan` the
//!   whole time and check each result against the model at some seq
//!   between the last write acknowledged before the read and the last one
//!   issued after it.
//!
//! The canary: for each flushed table the run also computes what a planted
//! bug, a flush that drops every shadowed version at or below `visible`
//! and ignores snapshots, would keep, and counts the live snapshots whose
//! reads that table would break. Each mode must hit the canary at least
//! once over its seeds: the scenario exercises snapshot-protected drops,
//! and the snapshot reads above would catch the bug.
//!
//! Separate tests hold a `Threads` flush at its table sync while readers
//! pin the sealed memtable and take snapshots, then release it.
//!
//! Seeds: `GLUON_FLUSH_DROP_SEEDS` (default 16 per mode), or
//! `GLUON_FLUSH_DROP_SEED=n` to replay one. A failure names its seed and
//! mode.

mod bg_util;
mod flush_drop_util;

use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use bg_util::{Ev, Gate, HookFs, OpenOnDrop, is_table, within};
use flush_drop_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::manifest::TableMeta;
use gluon_storage::{Db, Options, Snapshot};

const DIR: &str = "/db";
const OPS: u64 = 320;
const MAX_SNAPS: usize = 4;
const READERS: usize = 2;
const LONG: Duration = Duration::from_secs(60);

fn dir() -> &'static Path {
    Path::new(DIR)
}

fn options(mode: Background, rng: &mut SimRng) -> Options {
    {
        let mut o = Options::plain();
        o.memtable_bytes = 2048 + rng.below(4096) as usize;
        o.wal_segment_bytes = if rng.chance(1, 2) {
            1024 + rng.below(4096)
        } else {
            64 << 20
        };
        let _ = 128 + rng.below(512) as usize; // keeps the draws after it
        o.table_bytes = 2048 + rng.below(4096);
        // Nothing compacts by itself: every flushed table stays in L0
        // until `compact()`, so it can be read back.
        o.l0_compaction_trigger = 10_000;
        o.l0_stop_trigger = 10_000;
        // A merge of that many tables has a large reserve.
        o.memory_budget = 4 << 30;
        o.level_base_bytes = 1 << 40;
        o.level_multiplier = 10;
        o.sync_writes = false;
        o.block_cache_bytes = if rng.chance(1, 2) { 0 } else { 32 << 10 };
        o.background = mode;
        o.max_imms = 8;
        o
    }
}

/// What the concurrent readers share with the writer.
struct Shared {
    h: RwLock<History>,
    /// The last seq acknowledged and recorded in `h`.
    acked: AtomicU64,
    /// The largest seq a write in flight may get.
    issued: AtomicU64,
    stop: AtomicBool,
    reads: AtomicU64,
}

struct Live {
    snap: Snapshot,
    created: u64,
}

/// One snapshot's life, in op indices, for the `Threads` bounds.
#[derive(Debug, Clone, Copy)]
struct Life {
    seq: Seq,
    created: u64,
    dropped: Option<u64>,
}

#[derive(Debug, Default, Clone, Copy)]
struct Stats {
    tables: u64,
    versions: u64,
    dropped: u64,
    canary: u64,
    snapshot_checks: u64,
    reopens: u64,
    compactions: u64,
    reader_reads: u64,
    /// Flushed tables that broke the drop rule.
    violations: u64,
}

impl Stats {
    fn add(&mut self, o: &Stats) {
        self.tables += o.tables;
        self.versions += o.versions;
        self.dropped += o.dropped;
        self.canary += o.canary;
        self.snapshot_checks += o.snapshot_checks;
        self.reopens += o.reopens;
        self.compactions += o.compactions;
        self.reader_reads += o.reader_reads;
        self.violations += o.violations;
    }
}

struct Run {
    seed: u64,
    mode: Background,
    rng: SimRng,
    u: Vec<Vec<u8>>,
    opts: Options,
    raw: Arc<dyn Fs>,
    db: Option<Arc<Db>>,
    shared: Arc<Shared>,
    readers: Vec<JoinHandle<()>>,
    snaps: Vec<Live>,
    lives: Vec<Life>,
    /// Op index of each write, by its last seq.
    write_ops: Vec<(Seq, u64)>,
    known: BTreeSet<u64>,
    l0_seen: usize,
    flushed_upto: Seq,
    op: u64,
    trail: Vec<String>,
    stats: Stats,
    first_violation: Option<String>,
}

impl Run {
    fn new(seed: u64, mode: Background) -> Run {
        let mut rng = SimRng::new(seed.wrapping_mul(0x9E37_79B9) ^ 0x0022_D1FF);
        let opts = options(mode, &mut rng);
        let sim = SimFs::new();
        let raw: Arc<dyn Fs> = Arc::new(sim);
        let mut r = Run {
            seed,
            mode,
            rng,
            u: universe(),
            opts,
            raw,
            db: None,
            shared: Arc::new(Shared {
                h: RwLock::new(History::default()),
                acked: AtomicU64::new(0),
                issued: AtomicU64::new(0),
                stop: AtomicBool::new(false),
                reads: AtomicU64::new(0),
            }),
            readers: Vec::new(),
            snaps: Vec::new(),
            lives: Vec::new(),
            write_ops: Vec::new(),
            known: BTreeSet::new(),
            l0_seen: 0,
            flushed_upto: 0,
            op: 0,
            trail: Vec::new(),
            stats: Stats::default(),
            first_violation: None,
        };
        r.open();
        r
    }

    fn ctx(&self) -> String {
        let n = self.trail.len();
        format!(
            "{:?} seed {} (GLUON_FLUSH_DROP_SEED={}), op {} (recent: {})",
            self.mode,
            self.seed,
            self.seed,
            self.op,
            self.trail[n.saturating_sub(8)..].join(", ")
        )
    }

    fn note(&mut self, s: impl Into<String>) {
        self.trail.push(s.into());
    }

    fn db(&self) -> &Db {
        self.db.as_ref().expect("open")
    }

    fn h(&self) -> std::sync::RwLockReadGuard<'_, History> {
        self.shared.h.read().unwrap_or_else(|e| e.into_inner())
    }

    fn last(&self) -> Seq {
        self.h().last
    }

    fn open(&mut self) {
        let db = Db::open(Arc::clone(&self.raw), dir(), self.opts.clone())
            .unwrap_or_else(|e| panic!("{}: open: {e}", self.ctx()));
        self.db = Some(Arc::new(db));
        self.l0_seen = self.db().shape().tables.first().copied().unwrap_or(0);
        if self.mode == Background::Threads {
            self.start_readers();
        }
    }

    fn start_readers(&mut self) {
        self.shared.stop.store(false, Ordering::SeqCst);
        for i in 0..READERS {
            let db = Arc::clone(self.db.as_ref().unwrap());
            let sh = Arc::clone(&self.shared);
            let u = self.u.clone();
            let ctx = format!("{:?} seed {} reader {i}", self.mode, self.seed);
            let mut rng = SimRng::new(self.seed ^ ((i as u64 + 1) * 0x5151));
            self.readers.push(thread::spawn(move || {
                reader(&db, &sh, &u, &mut rng, &ctx);
            }));
        }
    }

    fn stop_readers(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        let readers = std::mem::take(&mut self.readers);
        for r in readers {
            if let Err(p) = r.join() {
                panic!("{}: a reader failed: {}", self.ctx(), panic_text(&*p));
            }
        }
        self.stats.reader_reads = self.shared.reads.load(Ordering::SeqCst);
    }

    /// The oldest seq a reader can read at, as the test knows it now.
    fn oldest_now(&self) -> Seq {
        self.snaps
            .iter()
            .map(|l| l.snap.seq())
            .min()
            .map_or(self.last(), |s| s.min(self.last()))
    }

    // -- ops ----------------------------------------------------------------

    fn write(&mut self) {
        if self.mode == Background::Manual {
            // Never let a write wait for a flush no thread will run.
            while self.db().shape().imms >= 6 {
                self.step();
            }
        }
        let (ops, batch) = rand_batch(&mut self.rng, &self.u, 3);
        let sync = self.rng.chance(1, 8);
        self.note(format!("write {}", ops.len()));
        let oldest = self.oldest_now();
        let n = ops.len() as u64;
        self.shared.issued.store(self.last() + n, Ordering::SeqCst);
        let s = self
            .db()
            .write(&batch, sync)
            .unwrap_or_else(|e| panic!("{}: write: {e}", self.ctx()));
        {
            let mut h = self.shared.h.write().unwrap_or_else(|e| e.into_inner());
            assert_eq!(s, h.last + n, "{}: seqs are contiguous", self.ctx());
            h.record_batch(&ops, s);
        }
        self.shared.acked.store(s, Ordering::SeqCst);
        self.write_ops.push((s, self.op));
        // `Inline` flushes inside the write, before its insert.
        self.observe(Some(oldest));
    }

    fn step(&mut self) -> bool {
        self.note("step");
        let oldest = self.oldest_now();
        let r = self
            .db()
            .run_background_once()
            .unwrap_or_else(|e| panic!("{}: step: {e}", self.ctx()));
        self.observe(Some(oldest));
        r
    }

    fn flush(&mut self) {
        self.note("flush");
        let oldest = self.oldest_now();
        self.db()
            .flush()
            .unwrap_or_else(|e| panic!("{}: flush: {e}", self.ctx()));
        self.observe(Some(oldest));
        self.check_all();
    }

    fn compact(&mut self) {
        if self.mode == Background::Threads {
            // Every sealed memtable flushed and seen before L0 is merged.
            self.flush();
        }
        self.note("compact");
        self.observe(Some(self.oldest_now()));
        self.db()
            .compact()
            .unwrap_or_else(|e| panic!("{}: compact: {e}", self.ctx()));
        let s = self.db().shape();
        assert_eq!(
            s.tables.first().copied().unwrap_or(0),
            0,
            "{}: compact left L0 tables: {s:?}",
            self.ctx()
        );
        self.l0_seen = 0;
        self.stats.compactions += 1;
        self.check_all();
    }

    fn reopen(&mut self) {
        self.note("reopen");
        if self.mode == Background::Threads {
            self.flush();
        }
        self.check_all();
        self.observe(Some(self.oldest_now()));
        self.stop_readers();
        let op = self.op;
        for l in self.snaps.drain(..) {
            let seq = l.snap.seq();
            if let Some(life) = self
                .lives
                .iter_mut()
                .rev()
                .find(|x| x.seq == seq && x.dropped.is_none())
            {
                life.dropped = Some(op);
            }
        }
        let db = Arc::try_unwrap(self.db.take().unwrap())
            .unwrap_or_else(|_| panic!("{}: the Db is still shared", self.ctx()));
        db.close()
            .unwrap_or_else(|e| panic!("{}: close: {e}", self.ctx()));
        self.open();
        self.stats.reopens += 1;
        self.check_all();
        // A snapshot right after the reopen reads the latest view.
        self.take_snapshot();
        self.check_all();
    }

    fn take_snapshot(&mut self) {
        if self.snaps.len() >= MAX_SNAPS {
            return;
        }
        self.note("snapshot");
        let snap = self.db().snapshot();
        let last = self.last();
        assert_eq!(snap.seq(), last, "{}: snapshot seq", self.ctx());
        self.lives.push(Life {
            seq: snap.seq(),
            created: self.op,
            dropped: None,
        });
        self.snaps.push(Live {
            snap,
            created: self.op,
        });
    }

    fn drop_snapshot(&mut self) {
        if self.snaps.is_empty() {
            return;
        }
        self.note("drop snapshot");
        let i = self.rng.below(self.snaps.len() as u64) as usize;
        let l = self.snaps.remove(i);
        let (seq, created) = (l.snap.seq(), l.created);
        drop(l);
        let op = self.op;
        if let Some(life) = self
            .lives
            .iter_mut()
            .find(|x| x.seq == seq && x.created == created && x.dropped.is_none())
        {
            life.dropped = Some(op);
        }
    }

    // -- checks -------------------------------------------------------------

    fn check_all(&mut self) {
        let ctx = self.ctx();
        let h = self.h().clone();
        let db = self.db();
        check_reads_at(db, None, h.last, &h, &self.u, &ctx);
        for l in &self.snaps {
            check_reads_at(
                db,
                Some(&l.snap),
                l.snap.seq(),
                &h,
                &self.u,
                &format!("{ctx}, snapshot at {}", l.snap.seq()),
            );
        }
        self.stats.snapshot_checks += self.snaps.len() as u64;
    }

    fn check_some(&mut self) {
        self.note("reads");
        let ctx = self.ctx();
        let h = self.h().clone();
        let k = rand_key(&mut self.rng, &self.u);
        let i = self.rng.below(self.snaps.len().max(1) as u64) as usize;
        let db = self.db();
        assert_eq!(
            db.get(&k).unwrap().as_ref(),
            h.get_at(&k, h.last),
            "{ctx}: get {}",
            show(&k)
        );
        if let Some(l) = self.snaps.get(i) {
            check_reads_at(
                db,
                Some(&l.snap),
                l.snap.seq(),
                &h,
                &self.u,
                &format!("{ctx}, snapshot at {}", l.snap.seq()),
            );
            self.stats.snapshot_checks += 1;
        }
    }

    /// Checks every L0 table that appeared since the last call. `oldest`
    /// is what the flush saw in `Inline` and `Manual`; `Threads` bounds it.
    fn observe(&mut self, oldest: Option<Seq>) {
        let n = self.db().shape().tables.first().copied().unwrap_or(0);
        if n == self.l0_seen {
            return;
        }
        self.l0_seen = n;
        let mut new: Vec<TableMeta> = l0_metas(&self.raw, dir())
            .into_iter()
            .filter(|m| !self.known.contains(&m.number))
            .collect();
        new.sort_by_key(|m| m.number);
        for m in new {
            self.known.insert(m.number);
            self.check_flushed(&m, oldest);
        }
    }

    fn check_flushed(&mut self, m: &TableMeta, oldest: Option<Seq>) {
        let ctx = format!(
            "{}, table {} (seqs {}..={})",
            self.ctx(),
            m.number,
            self.flushed_upto + 1,
            m.max_seq
        );
        let h = self.h().clone();
        let versions = h.versions_in(self.flushed_upto, m.max_seq);
        let entries = table_entries(&self.raw, dir(), m.number);
        assert_eq!(m.entries, entries.len() as u64, "{ctx}: manifest entries");
        let verdict = match (self.mode, oldest) {
            (Background::Threads, _) => {
                let (lo, hi) = self.bounds(m.max_seq);
                bounds_against_rule(&entries, &versions, lo, hi)
            }
            (_, Some(o)) => {
                // A self-check of the harness: the bounds `Threads` uses
                // hold the exact `oldest` where it is known.
                let (lo, hi) = self.bounds(m.max_seq);
                assert!(
                    lo <= o && o <= hi,
                    "{ctx}: harness self-check: the bounds {lo}..={hi} miss the exact oldest {o}"
                );
                table_against_rule(&entries, &versions, o)
            }
            (_, None) => unreachable!(),
        };
        // Recorded, not raised: the read checks run to the end of the run,
        // and the test fails on the first violation after all seeds.
        let dropped = verdict.unwrap_or_else(|p| {
            self.stats.violations += 1;
            self.first_violation.get_or_insert(format!("{ctx}: {p}"));
            versions.len().saturating_sub(entries.len())
        });
        self.stats.tables += 1;
        self.stats.versions += versions.len() as u64;
        self.stats.dropped += dropped as u64;
        if self.mode != Background::Threads {
            self.stats.canary += self.canary_hits(&h, &versions, m.max_seq);
        }
        self.flushed_upto = m.max_seq;
    }

    /// `(lo, hi)` bounds on the `oldest` of the flush of the memtable whose
    /// last seq is `top`, seen now (`Threads`).
    fn bounds(&self, top: Seq) -> (Seq, Seq) {
        let op_lo = self
            .write_ops
            .iter()
            .find(|(s, _)| *s == top)
            .map(|(_, o)| *o)
            .unwrap_or_else(|| panic!("{}: no write ended at seq {top}", self.ctx()));
        let op_hi = self.op;
        let mut lo = top;
        let mut hi = self.last();
        for l in &self.lives {
            let any = l.created <= op_hi && l.dropped.is_none_or(|d| d >= op_lo);
            let throughout = l.created <= op_lo && l.dropped.is_none_or(|d| d > op_hi);
            if any {
                lo = lo.min(l.seq);
            }
            if throughout {
                hi = hi.min(l.seq);
            }
        }
        (lo.min(hi), hi)
    }

    /// How many live snapshots a flush that ignored them would break: for
    /// each, whether some key of the memtable would then read a different
    /// value at its seq.
    fn canary_hits(&self, h: &History, versions: &[V], top: Seq) -> u64 {
        let kept = mutant_ignoring_snapshots(versions, h.last);
        let mut hits = 0;
        for l in &self.snaps {
            let s = l.snap.seq();
            let broken = versions.iter().any(|v| {
                let want = h.get_at(&v.key, s);
                // What a read at `s` would find: older versions, the
                // mutant's survivors, and anything newer than the table.
                let got = h
                    .versions_of(&v.key, s)
                    .into_iter()
                    .find(|(seq, _)| {
                        *seq <= self.flushed_upto
                            || *seq > top
                            || kept.iter().any(|k| k.key == v.key && k.seq == *seq)
                    })
                    .and_then(|(_, val)| val);
                got.as_ref() != want
            });
            if broken {
                hits += 1;
            }
        }
        hits
    }
}

/// The `Threads` check: every version required at `hi` is present, and
/// nothing dropped at `lo` is. Returns how many versions were dropped.
fn bounds_against_rule(actual: &[V], versions: &[V], lo: Seq, hi: Seq) -> Result<usize, String> {
    let strict = expected(versions, hi);
    let loose = expected(versions, lo);
    for v in &strict.required {
        if !actual.contains(v) {
            return Err(format!(
                "missing {}@{}, required with oldest anywhere in {lo}..={hi}",
                show(&v.key),
                v.seq
            ));
        }
    }
    for v in actual {
        if !versions.contains(v) {
            return Err(format!(
                "holds {}@{}, not a version of this memtable",
                show(&v.key),
                v.seq
            ));
        }
        if !loose.required.contains(v) {
            return Err(format!(
                "kept shadowed {}@{}, which a flush with oldest anywhere in {lo}..={hi} drops \
                 ({} versions, table holds {})",
                show(&v.key),
                v.seq,
                versions.len(),
                actual.len()
            ));
        }
    }
    Ok(versions.len() - actual.len())
}

/// A concurrent reader: `get` and `scan` with no snapshot, each checked
/// against the model at some seq between the last acknowledged write
/// before it and the last issued after it.
fn reader(db: &Db, sh: &Shared, u: &[Vec<u8>], rng: &mut SimRng, ctx: &str) {
    while !sh.stop.load(Ordering::SeqCst) {
        let a = sh.acked.load(Ordering::SeqCst);
        let k = rand_key(rng, u);
        let scan = rng.chance(1, 4);
        let got_get = (!scan).then(|| db.get(&k));
        let got_scan = scan.then(|| db.scan(b"", None, usize::MAX));
        let b = sh.issued.load(Ordering::SeqCst).max(a);
        // Wait until every write that may have been seen is in the model.
        let deadline = Instant::now() + LONG;
        while sh.acked.load(Ordering::SeqCst) < b {
            if sh.stop.load(Ordering::SeqCst) && sh.acked.load(Ordering::SeqCst) < b {
                // The writer stopped mid-write (it never does in a
                // passing run); the read cannot be judged.
                return;
            }
            assert!(Instant::now() < deadline, "{ctx}: writer stuck");
            thread::yield_now();
        }
        let h = sh.h.read().unwrap_or_else(|e| e.into_inner());
        if let Some(r) = got_get {
            let r = r.unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
            assert!(
                (a..=b).any(|s| h.get_at(&k, s) == r.as_ref()),
                "{ctx}: get {} returned {:?}, not the model at any seq in {a}..={b}",
                show(&k),
                r.as_ref().map(Vec::len)
            );
        }
        if let Some(r) = got_scan {
            let r = r.unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
            assert!(
                (a..=b).any(|s| {
                    let m = h.view_at(s);
                    m.len() == r.len()
                        && m.iter()
                            .zip(&r)
                            .all(|((k1, v1), (k2, v2))| k1 == k2 && v1 == v2)
                }),
                "{ctx}: scan of {} pairs is not the model at any seq in {a}..={b}",
                r.len()
            );
        }
        sh.reads.fetch_add(1, Ordering::Relaxed);
    }
}

fn run_seed(seed: u64, mode: Background) -> (Stats, Option<String>) {
    let mut r = Run::new(seed, mode);
    for _ in 0..OPS {
        r.op += 1;
        match r.rng.below(100) {
            0..=54 => r.write(),
            55..=62 => r.take_snapshot(),
            63..=68 => r.drop_snapshot(),
            69..=74 => r.flush(),
            75..=78 => r.compact(),
            79..=80 => r.reopen(),
            81..=88 if mode == Background::Manual => {
                let _ = r.step();
                r.check_all();
            }
            _ => r.check_some(),
        }
        if r.op.is_multiple_of(16) {
            r.check_all();
        }
    }
    // A final flush and compaction with the snapshots still live.
    r.flush();
    r.compact();
    r.reopen();
    r.stop_readers();
    (r.stats, r.first_violation)
}

fn run_mode(mode: Background) -> Stats {
    let mut total = Stats::default();
    let mut first_violation = None;
    for seed in seeds("GLUON_FLUSH_DROP_SEEDS", "GLUON_FLUSH_DROP_SEED", 16) {
        match catch_unwind(AssertUnwindSafe(|| run_seed(seed, mode))) {
            Ok((s, v)) => {
                total.add(&s);
                if first_violation.is_none() {
                    first_violation = v;
                }
            }
            Err(p) => panic!(
                "{mode:?} seed {seed} failed (replay with GLUON_FLUSH_DROP_SEED={seed}): {}",
                panic_text(&*p)
            ),
        }
    }
    eprintln!("{mode:?}: {total:?}");
    assert!(
        total.tables > 0,
        "{mode:?}: no table was flushed: {total:?}"
    );
    if let Some(v) = first_violation {
        panic!(
            "{mode:?}: {} of {} flushed tables broke the drop rule; the first: {v}",
            total.violations, total.tables
        );
    }
    assert!(
        total.dropped > 0,
        "{mode:?}: no flush dropped a version over {} tables of {} versions",
        total.tables,
        total.versions
    );
    assert!(
        total.reopens > 0 && total.compactions > 0,
        "{mode:?}: {total:?}"
    );
    total
}

#[test]
fn model_differential_inline() {
    let t = run_mode(Background::Inline);
    assert!(t.canary > 0, "Inline: the canary never fired: {t:?}");
}

#[test]
fn model_differential_manual() {
    let t = run_mode(Background::Manual);
    assert!(t.canary > 0, "Manual: the canary never fired: {t:?}");
}

#[test]
fn model_differential_threads() {
    let t = run_mode(Background::Threads);
    assert!(
        t.reader_reads > 0,
        "Threads: the readers read nothing: {t:?}"
    );
}

/// The canary on its own: on a fixed history the planted bug (ignore
/// snapshots, keep only each key's newest version) breaks a live snapshot,
/// and the rule does not.
#[test]
fn canary_a_flush_that_ignores_snapshots_breaks_a_snapshot_read() {
    let mut h = History::default();
    h.record(b"k", 1, Some(b"old"));
    h.record(b"k", 2, Some(b"seen"));
    let snap = 2;
    h.record(b"k", 3, Some(b"new"));
    h.record(b"j", 4, None);
    let versions = h.versions_in(0, h.last);
    let mutant = mutant_ignoring_snapshots(&versions, h.last);
    let rule = expected(&versions, snap);
    let read = |kept: &[V]| {
        kept.iter()
            .filter(|v| v.key == b"k" && v.seq <= snap)
            .map(|v| v.value.clone())
            .next()
            .flatten()
    };
    assert_eq!(read(&rule.required), Some(b"seen".to_vec()));
    assert_ne!(read(&mutant), Some(b"seen".to_vec()), "the mutant kept it");
    assert_eq!(rule.dropped.len(), 1, "{rule:?}");
}

// ---------------------------------------------------------------------------
// Threads: readers pinning during a held flush

/// `Threads` mode. A memtable of hot overwrites with a snapshot S0 in the
/// middle is sealed by `flush()`, whose flush is held at its table sync. While
/// it is held, readers that pinned before the hold and readers that start
/// during it (each taking snapshots, all after S0, so S0 stays the oldest) read
/// the sealed memtable; the writer overwrites the hot keys again and takes and
/// drops snapshots of its own. The flush is released and the readers go on
/// across the install. Every snapshot read matches the model exactly. The
/// flushed table is exactly the rule at S0, whether or not S0 was released
/// during the hold: `oldest` is computed once, before the merge.
#[test]
fn readers_pinning_during_a_held_flush_read_the_model() {
    for release_s0_during_hold in [false, true] {
        for seed in 0..3u64 {
            let ctx = format!("seed {seed}, S0 released during the hold: {release_s0_during_hold}");
            held_flush(seed, release_s0_during_hold, &ctx);
        }
    }
}

fn held_flush(seed: u64, release_s0: bool, ctx: &str) {
    let mut rng = SimRng::new(0x0022_4E1D ^ seed);
    let sim = SimFs::new();
    let raw: Arc<dyn Fs> = Arc::new(sim.clone());
    let fs = HookFs::over(&sim);
    let o = {
        let mut o = Options::plain();
        o.memtable_bytes = 8 << 20;
        o.l0_compaction_trigger = 10_000;
        o.l0_stop_trigger = 10_000;
        // A merge of that many tables has a large reserve.
        o.memory_budget = 4 << 30;
        o.level_base_bytes = 1 << 40;
        o.block_cache_bytes = if seed.is_multiple_of(2) { 0 } else { 64 << 10 };
        o.background = Background::Threads;
        o
    };
    let db = Arc::new(Db::open(fs.clone(), dir(), o.clone()).unwrap());
    let sh = Arc::new(Shared {
        h: RwLock::new(History::default()),
        acked: AtomicU64::new(0),
        issued: AtomicU64::new(0),
        stop: AtomicBool::new(false),
        reads: AtomicU64::new(0),
    });
    let u = universe();
    let put = |rng: &mut SimRng, hot_only: bool| {
        let k = if hot_only {
            u[rng.below(HOT as u64) as usize].clone()
        } else {
            rand_key(rng, &u)
        };
        let v = rand_value(rng);
        sh.issued
            .store(sh.acked.load(Ordering::SeqCst) + 1, Ordering::SeqCst);
        let s = db.put(&k, &v).unwrap();
        sh.h.write().unwrap().record(&k, s, Some(&v));
        sh.acked.store(s, Ordering::SeqCst);
    };
    for _ in 0..120 {
        put(&mut rng, false);
    }
    let s0 = db.snapshot();
    for _ in 0..120 {
        put(&mut rng, true);
    }
    let sealed_last = sh.acked.load(Ordering::SeqCst);

    // Snapshot readers started before the hold: each pins a snapshot taken
    // now (after S0) and reads it again and again across the flush.
    let installed = Arc::new(AtomicBool::new(false));
    let mut readers = Vec::new();
    for i in 0..3u64 {
        let (db, sh, installed) = (Arc::clone(&db), Arc::clone(&sh), Arc::clone(&installed));
        let u = u.clone();
        let ctx = format!("{ctx}, snapshot reader {i}");
        readers.push(thread::spawn(move || {
            snapshot_reader(&db, &sh, &u, &installed, i, &ctx)
        }));
    }
    // Plain readers too.
    for i in 0..2u64 {
        let (db, sh) = (Arc::clone(&db), Arc::clone(&sh));
        let u = u.clone();
        let ctx = format!("{ctx}, plain reader {i}");
        let mut r = SimRng::new(seed ^ (i + 7));
        readers.push(thread::spawn(move || reader(&db, &sh, &u, &mut r, &ctx)));
    }

    let gate = Gate::new();
    let _open = OpenOnDrop(Arc::clone(&gate));
    {
        let gate = Arc::clone(&gate);
        fs.set_hook(move |ev| {
            if matches!(ev, Ev::Sync(p) if is_table(p)) {
                gate.pass();
            }
            Ok(())
        });
    }
    let flusher = {
        let db = Arc::clone(&db);
        thread::spawn(move || db.flush())
    };
    assert!(
        gate.wait_waiters(1, LONG),
        "{ctx}: the flush never reached its table sync"
    );
    // While held: more overwrites into the new memtable, snapshots taken
    // and dropped, readers running.
    let mut s0 = Some(s0);
    let mut mine = Vec::new();
    for i in 0..60 {
        put(&mut rng, true);
        if i % 10 == 0 {
            mine.push(db.snapshot());
        }
        if i % 15 == 0 && !mine.is_empty() {
            mine.remove(0);
        }
        if i == 30 && release_s0 {
            s0 = None;
        }
    }
    assert!(
        !gate.is_open() && gate.waiting() >= 1,
        "{ctx}: the flush was not held"
    );
    let before = sh.reads.load(Ordering::SeqCst);
    gate.open();
    within("the held flush", LONG, move || flusher.join().unwrap())
        .unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
    fs.clear_hook();
    installed.store(true, Ordering::SeqCst);
    for _ in 0..40 {
        put(&mut rng, true);
    }
    // Let the readers read across the install before stopping them.
    let deadline = Instant::now() + LONG;
    while sh.reads.load(Ordering::SeqCst) < before + 50 {
        assert!(Instant::now() < deadline, "{ctx}: readers made no progress");
        thread::yield_now();
    }
    sh.stop.store(true, Ordering::SeqCst);
    for r in readers {
        if let Err(p) = r.join() {
            panic!("{ctx}: a reader failed: {}", panic_text(&*p));
        }
    }

    // The flushed table: exactly the rule at S0.
    let h = sh.h.read().unwrap().clone();
    let l0 = l0_metas(&raw, dir());
    let t = l0
        .iter()
        .find(|m| m.max_seq == sealed_last)
        .unwrap_or_else(|| panic!("{ctx}: no L0 table ends at {sealed_last}: {l0:?}"));
    let entries = table_entries(&raw, dir(), t.number);
    let versions = h.versions_in(0, sealed_last);
    let s0_seq = 120;
    let dropped = check_table(&entries, &versions, s0_seq, ctx);
    assert!(dropped > 0, "{ctx}: nothing dropped");
    // Snapshots still live read the model, also after a compaction.
    if let Some(s) = &s0 {
        assert_eq!(s.seq(), s0_seq);
        check_reads_at(&db, Some(s), s.seq(), &h, &u, ctx);
    }
    for s in &mine {
        check_reads_at(&db, Some(s), s.seq(), &h, &u, ctx);
    }
    db.flush().unwrap();
    db.compact().unwrap();
    if let Some(s) = &s0 {
        check_reads_at(&db, Some(s), s.seq(), &h, &u, &format!("{ctx}, compacted"));
    }
    for s in &mine {
        check_reads_at(&db, Some(s), s.seq(), &h, &u, &format!("{ctx}, compacted"));
    }
    check_reads_at(&db, None, h.last, &h, &u, &format!("{ctx}, compacted"));
    drop((s0, mine));
}

/// Takes a snapshot, reads it (`get_at` of every key, `scan_at`) many
/// times, and checks each read against the model at the snapshot's seq;
/// then takes another. Keeps its first snapshot for its whole life, so
/// that snapshot is read both before and after the install.
fn snapshot_reader(db: &Db, sh: &Shared, u: &[Vec<u8>], installed: &AtomicBool, i: u64, ctx: &str) {
    let first = db.snapshot();
    let mut after_install = 0u64;
    let mut n = 0u64;
    loop {
        // Stop when told, but only after reading across the install (if
        // it happened: a failing test stops the readers without one).
        if sh.stop.load(Ordering::SeqCst)
            && (after_install >= 3 || !installed.load(Ordering::SeqCst))
        {
            break;
        }
        let fresh = (n % 3 == i % 3).then(|| db.snapshot());
        for snap in std::iter::once(&first).chain(fresh.as_ref()) {
            let seq = snap.seq();
            let deadline = Instant::now() + LONG;
            while sh.acked.load(Ordering::SeqCst) < seq {
                assert!(Instant::now() < deadline, "{ctx}: writer stuck");
                thread::yield_now();
            }
            let h = sh.h.read().unwrap_or_else(|e| e.into_inner()).clone();
            check_reads_at(
                db,
                Some(snap),
                seq,
                &h,
                u,
                &format!("{ctx}, snapshot at {seq}"),
            );
        }
        if installed.load(Ordering::SeqCst) {
            after_install += 1;
        }
        n += 1;
        sh.reads.fetch_add(1, Ordering::Relaxed);
    }
}
