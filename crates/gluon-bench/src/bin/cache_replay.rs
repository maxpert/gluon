//! `cache_replay`: replays a block cache access trace (`gluon-bench run
//! --cache-trace FILE`) through page-cache policies at the same capacity,
//! charge per page and sharding, and reports the device reads per op each
//! would have done.
//!
//! ```text
//! cache_replay [--device-rate R] [--meta-page-share P] [--one-shard] FILE...
//! ```
//!
//! Each `FILE` is a trace and `FILE.json` its head (the run's ops, queries
//! and `query_read_ops`, the cache's capacity, shards and charges).
//!
//! # Model
//!
//! - **References.** Every recorded `get` (hit or miss) is a reference to
//!   its page. Under a policy, a reference the policy holds is a hit;
//!   otherwise it is a miss, the page is read (one device read: checked
//!   against the run's `query_read_ops`) and the policy decides whether to
//!   keep it. Inserts in the trace are the engine's admissions under
//!   the engine's own policy; the other policies make their own.
//! - **Capacity.** Each shard holds `shard_capacity / (page_charge +
//!   entry_overhead)` pages (every entry of the engine's page cache is
//!   charged the same), on the same shard as in the engine.
//! - **Phases.** The trace's mark splits the warm-up (a full scan) from the
//!   timed run. Every policy sees both; misses are counted in the timed
//!   run only.
//! - **`--one-shard`** adds every policy but `today` again over one shard
//!   holding all the shards' pages: what the sharding itself costs.
//!
//! # Policies
//!
//! - `today`: the engine's own `BlockCache` (S3-FIFO for `Normal` pages, the
//!   other classes beside it), driven with the recorded gets and inserts in
//!   order; every get's hit or miss and every insert's outcome are compared
//!   with the record (the trace's validation). A trace recorded by a build
//!   replays with 0 mismatches only through that build's policy. The engine's
//!   ghost (about 16 bytes a key, charged against its shard) takes data room
//!   the models below do not charge; The replay's cache is sized as the
//!   engine's (`BlockCache::sized_for`), ghost and all.
//! - `lru`: least recently used.
//! - `s3fifo`, `s3fifo-1`: S3-FIFO (Yang et al., SOSP 2023), the model
//!   (the engine's `today` is `s3fifo-1` with its ghost charged, and stops
//!   an eviction at the first entry it evicts): a 10% small
//!   FIFO, a 90% main FIFO with up to 3 reinsertions, and a ghost FIFO the
//!   size of main; a page leaves small for main when its count is above 1
//!   (`s3fifo`, the paper's Algorithm 1) or above 0 (`s3fifo-1`).
//! - `wtinylfu`, `wtinylfu-20`: W-TinyLFU (Caffeine): an LRU window of 1%
//!   (20%) of the shard, a segmented LRU main (80% protected), and
//!   TinyLFU admission from window to main by a count-min sketch of 4-bit
//!   counters (16 per page of capacity, 4 hashes), halved every 10 ×
//!   capacity accesses.
//! - `arc`: ARC (Megiddo and Modha, FAST 2003).
//! - `lfu-oracle`: the pages most referenced in the timed run, fixed, as
//!   if loaded before it (the best any frequency-based policy can do under
//!   an independent reference model).
//! - `belady`: Belady's MIN with bypass (OPT): on a miss the page whose
//!   next reference is farthest, the missed page included, is not kept.
//!   The bound for any policy, per shard. `belady-forced`: MIN admitting
//!   every miss.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;

use gluon_storage::cache::{BlockCache, InsertOutcome, Priority, TraceEvent, TraceKind};
use serde::Deserialize;

/// The trace's head (`FILE.json`), as `gluon-bench` writes it.
#[derive(Debug, Clone, Deserialize)]
struct Head {
    workload: String,
    ops: u64,
    queries: u64,
    query_read_ops: u64,
    readers: u64,
    capacity: u64,
    shards: u64,
    shard_capacity: u64,
    page_charge: u64,
    entry_overhead: u64,
    events: u64,
}

/// One recorded event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ev {
    Get {
        key: Key,
        shard: u16,
        hit: bool,
    },
    Insert {
        key: Key,
        shard: u16,
        prio: Priority,
        outcome: InsertOutcome,
    },
    Erase {
        file: u64,
    },
    Mark,
}

/// A page: `(file, index)`, the cache's key.
type Key = (u64, u64);

fn prio_of(code: u8) -> Result<Priority, String> {
    Ok(match code {
        1 => Priority::Normal,
        2 => Priority::Low,
        3 => Priority::Meta,
        c => return Err(format!("bad priority code {c}")),
    })
}

/// Parses `gluon-bench`'s 24-byte events.
fn parse_events(bytes: &[u8]) -> Result<Vec<Ev>, String> {
    if !bytes.len().is_multiple_of(24) {
        return Err(format!("{} bytes is not whole 24-byte events", bytes.len()));
    }
    let u64_at = |b: &[u8], at: usize| {
        let mut w = [0u8; 8];
        w.copy_from_slice(&b[at..at + 8]);
        u64::from_le_bytes(w)
    };
    let (events, _) = bytes.as_chunks::<24>();
    events
        .iter()
        .map(|e| {
            let key = (u64_at(e, 0), u64_at(e, 8));
            let shard = u16::from_le_bytes([e[16], e[17]]);
            Ok(match e[18] {
                0 | 1 => Ev::Get {
                    key,
                    shard,
                    hit: e[18] == 0,
                },
                2 => Ev::Insert {
                    key,
                    shard,
                    prio: prio_of(e[19])?,
                    outcome: match e[20] {
                        0 => InsertOutcome::Admitted(prio_of(e[21])?),
                        1 => InsertOutcome::Held,
                        2 => InsertOutcome::Bypassed,
                        3 => InsertOutcome::TooLarge,
                        c => return Err(format!("bad outcome code {c}")),
                    },
                },
                3 => Ev::Erase { file: key.0 },
                4 => Ev::Mark,
                c => return Err(format!("bad kind code {c}")),
            })
        })
        .collect()
}

/// An entry's class, a place in [`CLASS_NAMES`], from its key's second word. The top
/// two bits say what an unpacked block is (`BlockId`); they are 0 for a metadata
/// page, which has 2 (index) or 3 (filter) in its low bits.
fn class_of(key: Key) -> usize {
    match key.1 >> 62 {
        0 if key.1 & 3 == 3 => 1,
        0 => 0,
        1 => 2,
        2 => 3,
        _ if key.1 >> 32 & 1 == 0 => 4,
        _ => 5,
    }
}

/// An index or filter page of a table held as a shell; a value block; a piece of a
/// long value; a long value whole; the keys of a frame.
const CLASS_NAMES: [&str; 6] = ["index", "filter", "block", "piece", "value", "keys"];

// ---------------------------------------------------------------------------
// Ordered sets: the lists every policy is made of.

/// An insertion-ordered set: `push` puts a key at the newest end, `pop`
/// takes the oldest. Moving a key is `remove` then `push`.
#[derive(Debug, Default)]
struct Order {
    at: HashMap<Key, u64>,
    by: BTreeMap<u64, Key>,
    next: u64,
}

impl Order {
    fn len(&self) -> usize {
        self.at.len()
    }

    fn contains(&self, k: &Key) -> bool {
        self.at.contains_key(k)
    }

    fn push(&mut self, k: Key) {
        self.remove(&k);
        self.at.insert(k, self.next);
        self.by.insert(self.next, k);
        self.next += 1;
    }

    fn remove(&mut self, k: &Key) -> bool {
        match self.at.remove(k) {
            Some(s) => {
                self.by.remove(&s);
                true
            }
            None => false,
        }
    }

    /// The oldest key, removed.
    fn pop(&mut self) -> Option<Key> {
        let (_, k) = self.by.pop_first()?;
        self.at.remove(&k);
        Some(k)
    }

    /// The oldest key.
    fn oldest(&self) -> Option<Key> {
        self.by.first_key_value().map(|(_, k)| *k)
    }
}

/// A policy over one shard of `cap` pages: `access` returns whether the
/// page was held, and on a miss admits it (or not) by the policy's rule.
trait Policy {
    fn access(&mut self, k: Key) -> bool;
    fn len(&self) -> usize;
}

// --- LRU -------------------------------------------------------------------

struct Lru {
    cap: usize,
    list: Order,
}

impl Lru {
    fn new(cap: usize) -> Lru {
        Lru {
            cap,
            list: Order::default(),
        }
    }
}

impl Policy for Lru {
    fn access(&mut self, k: Key) -> bool {
        let hit = self.list.contains(&k);
        if !hit && self.list.len() >= self.cap {
            self.list.pop();
        }
        self.list.push(k);
        hit
    }

    fn len(&self) -> usize {
        self.list.len()
    }
}

// --- S3-FIFO ---------------------------------------------------------------

struct S3Fifo {
    cap: usize,
    small_cap: usize,
    main_cap: usize,
    /// Leaves small for main when its count is above this.
    threshold: u8,
    small: Order,
    main: Order,
    ghost: Order,
    freq: HashMap<Key, u8>,
}

impl S3Fifo {
    fn new(cap: usize, threshold: u8) -> S3Fifo {
        let small_cap = (cap / 10).max(1);
        S3Fifo {
            cap,
            small_cap,
            main_cap: cap - small_cap,
            threshold,
            small: Order::default(),
            main: Order::default(),
            ghost: Order::default(),
            freq: HashMap::new(),
        }
    }

    fn evict(&mut self) {
        if self.small.len() >= self.small_cap || self.main.len() == 0 {
            self.evict_small();
        } else {
            self.evict_main();
        }
    }

    fn evict_small(&mut self) {
        while let Some(t) = self.small.pop() {
            let f = self.freq.get(&t).copied().unwrap_or(0);
            if f > self.threshold {
                self.main.push(t);
                if self.main.len() >= self.main_cap {
                    self.evict_main();
                }
            } else {
                self.freq.remove(&t);
                self.ghost.push(t);
                if self.ghost.len() > self.main_cap {
                    self.ghost.pop();
                }
                return;
            }
        }
    }

    fn evict_main(&mut self) {
        while let Some(t) = self.main.pop() {
            let f = self.freq.get_mut(&t).expect("a held page has a count");
            if *f > 0 {
                *f -= 1;
                self.main.push(t);
            } else {
                self.freq.remove(&t);
                return;
            }
        }
    }
}

impl Policy for S3Fifo {
    fn access(&mut self, k: Key) -> bool {
        if let Some(f) = self.freq.get_mut(&k) {
            *f = (*f + 1).min(3);
            return true;
        }
        while self.small.len() + self.main.len() >= self.cap {
            self.evict();
        }
        if self.ghost.remove(&k) {
            self.main.push(k);
        } else {
            self.small.push(k);
        }
        self.freq.insert(k, 0);
        false
    }

    fn len(&self) -> usize {
        self.small.len() + self.main.len()
    }
}

// --- W-TinyLFU -------------------------------------------------------------

/// A count-min sketch of 4-bit counters, halved every `sample` increments.
struct Sketch {
    counters: Vec<u8>,
    mask: usize,
    adds: usize,
    sample: usize,
}

impl Sketch {
    fn new(cap: usize) -> Sketch {
        let width = (cap.max(1).next_power_of_two() * 16).max(64);
        Sketch {
            counters: vec![0; width],
            mask: width - 1,
            adds: 0,
            sample: 10 * cap.max(1),
        }
    }

    fn slots(&self, k: Key) -> [usize; 4] {
        let mut out = [0; 4];
        for (i, o) in out.iter_mut().enumerate() {
            let mut h =
                k.0 ^ k.1.rotate_left(29) ^ (0x9E37_79B9_7F4A_7C15u64.wrapping_mul(i as u64 + 1));
            h ^= h >> 33;
            h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
            h ^= h >> 33;
            h = h.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
            h ^= h >> 33;
            *o = h as usize & self.mask;
        }
        out
    }

    fn add(&mut self, k: Key) {
        let s = self.slots(k);
        let mut added = false;
        for i in s {
            if self.counters[i] < 15 {
                self.counters[i] += 1;
                added = true;
            }
        }
        if added {
            self.adds += 1;
            if self.adds >= self.sample {
                for c in &mut self.counters {
                    *c /= 2;
                }
                self.adds /= 2;
            }
        }
    }

    fn estimate(&self, k: Key) -> u8 {
        self.slots(k)
            .iter()
            .map(|&i| self.counters[i])
            .min()
            .unwrap_or(0)
    }
}

struct WTinyLfu {
    window_cap: usize,
    main_cap: usize,
    protected_cap: usize,
    window: Order,
    probation: Order,
    protected: Order,
    sketch: Sketch,
}

impl WTinyLfu {
    fn new(cap: usize, window_pct: usize) -> WTinyLfu {
        let window_cap = (cap * window_pct / 100).max(1);
        let main_cap = cap - window_cap;
        WTinyLfu {
            window_cap,
            main_cap,
            protected_cap: main_cap * 8 / 10,
            window: Order::default(),
            probation: Order::default(),
            protected: Order::default(),
            sketch: Sketch::new(cap),
        }
    }
}

impl Policy for WTinyLfu {
    fn access(&mut self, k: Key) -> bool {
        self.sketch.add(k);
        if self.window.contains(&k) {
            self.window.push(k);
            return true;
        }
        if self.protected.contains(&k) {
            self.protected.push(k);
            return true;
        }
        if self.probation.remove(&k) {
            self.protected.push(k);
            if self.protected.len() > self.protected_cap
                && let Some(d) = self.protected.pop()
            {
                self.probation.push(d);
            }
            return true;
        }
        self.window.push(k);
        if self.window.len() > self.window_cap
            && let Some(cand) = self.window.pop()
        {
            if self.probation.len() + self.protected.len() < self.main_cap {
                self.probation.push(cand);
            } else {
                let victim = self.probation.oldest().or_else(|| self.protected.oldest());
                if let Some(v) = victim
                    && self.sketch.estimate(cand) > self.sketch.estimate(v)
                {
                    if !self.probation.remove(&v) {
                        self.protected.remove(&v);
                    }
                    self.probation.push(cand);
                }
                // Otherwise the candidate is dropped.
            }
        }
        false
    }

    fn len(&self) -> usize {
        self.window.len() + self.probation.len() + self.protected.len()
    }
}

// --- ARC -------------------------------------------------------------------

struct Arc_ {
    c: usize,
    p: f64,
    t1: Order,
    t2: Order,
    b1: Order,
    b2: Order,
}

impl Arc_ {
    fn new(c: usize) -> Arc_ {
        Arc_ {
            c,
            p: 0.0,
            t1: Order::default(),
            t2: Order::default(),
            b1: Order::default(),
            b2: Order::default(),
        }
    }

    fn replace(&mut self, in_b2: bool) {
        let t1 = self.t1.len();
        if t1 >= 1 && ((in_b2 && t1 as f64 == self.p) || t1 as f64 > self.p) {
            if let Some(x) = self.t1.pop() {
                self.b1.push(x);
            }
        } else if let Some(x) = self.t2.pop() {
            self.b2.push(x);
        } else if let Some(x) = self.t1.pop() {
            self.b1.push(x);
        }
    }
}

impl Policy for Arc_ {
    fn access(&mut self, k: Key) -> bool {
        let c = self.c;
        if self.t1.remove(&k) || self.t2.contains(&k) {
            self.t2.push(k);
            return true;
        }
        if self.b1.contains(&k) {
            let d = (self.b2.len() as f64 / self.b1.len() as f64).max(1.0);
            self.p = (self.p + d).min(c as f64);
            self.replace(false);
            self.b1.remove(&k);
            self.t2.push(k);
            return false;
        }
        if self.b2.contains(&k) {
            let d = (self.b1.len() as f64 / self.b2.len() as f64).max(1.0);
            self.p = (self.p - d).max(0.0);
            self.replace(true);
            self.b2.remove(&k);
            self.t2.push(k);
            return false;
        }
        let l1 = self.t1.len() + self.b1.len();
        let total = l1 + self.t2.len() + self.b2.len();
        if l1 == c {
            if self.t1.len() < c {
                self.b1.pop();
                self.replace(false);
            } else {
                self.t1.pop();
            }
        } else if total >= c {
            if total >= 2 * c {
                self.b2.pop();
            }
            self.replace(false);
        }
        self.t1.push(k);
        false
    }

    fn len(&self) -> usize {
        self.t1.len() + self.t2.len()
    }
}

// ---------------------------------------------------------------------------
// Replays.

/// Misses in the timed run, by class, and in all.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Misses {
    by_class: [u64; CLASS_NAMES.len()],
}

impl Misses {
    fn add(&mut self, k: Key) {
        self.by_class[class_of(k)] += 1;
    }

    fn total(&self) -> u64 {
        self.by_class.iter().sum()
    }

    fn meta(&self) -> u64 {
        self.by_class[0] + self.by_class[1]
    }
}

/// A trace's references: every get, in order, with its shard, and where
/// the timed run starts.
struct Refs {
    refs: Vec<(Key, u16)>,
    timed_from: usize,
}

fn refs_of(events: &[Ev]) -> Refs {
    let mut refs = Vec::new();
    let mut timed_from = None;
    for e in events {
        match *e {
            Ev::Get { key, shard, .. } => refs.push((key, shard)),
            Ev::Mark if timed_from.is_none() => timed_from = Some(refs.len()),
            _ => {}
        }
    }
    Refs {
        timed_from: timed_from.unwrap_or(0),
        refs,
    }
}

/// Runs `make`'s policy, one per shard, over `r`.
fn replay_policy(
    r: &Refs,
    shards: usize,
    cap: usize,
    make: &dyn Fn(usize) -> Box<dyn Policy>,
) -> Misses {
    let mut ps: Vec<Box<dyn Policy>> = (0..shards).map(|_| make(cap)).collect();
    let mut m = Misses::default();
    for (i, &(k, s)) in r.refs.iter().enumerate() {
        let p = &mut ps[usize::from(s)];
        let hit = p.access(k);
        debug_assert!(p.len() <= cap);
        if !hit && i >= r.timed_from {
            m.add(k);
        }
    }
    m
}

/// Belady's MIN per shard; with `bypass`, a missed page whose next
/// reference is no nearer than every held page's is not kept (OPT).
fn replay_belady(r: &Refs, shards: usize, cap: usize, bypass: bool) -> Misses {
    let n = r.refs.len();
    let mut next = vec![usize::MAX; n];
    let mut seen: HashMap<Key, usize> = HashMap::new();
    for i in (0..n).rev() {
        let k = r.refs[i].0;
        if let Some(j) = seen.insert(k, i) {
            next[i] = j;
        }
    }
    drop(seen);
    // Per shard: held page -> its next reference, and the set ordered by it.
    let mut held: Vec<HashMap<Key, usize>> = (0..shards).map(|_| HashMap::new()).collect();
    let mut order: Vec<BTreeSet<(usize, Key)>> = (0..shards).map(|_| BTreeSet::new()).collect();
    let mut m = Misses::default();
    for (i, &(k, s)) in r.refs.iter().enumerate() {
        let s = usize::from(s);
        let (h, o) = (&mut held[s], &mut order[s]);
        if let Some(at) = h.get_mut(&k) {
            o.remove(&(*at, k));
            *at = next[i];
            o.insert((next[i], k));
            continue;
        }
        if i >= r.timed_from {
            m.add(k);
        }
        if h.len() >= cap {
            let &(far, victim) = o.last().expect("a full shard holds a page");
            if bypass && next[i] >= far {
                continue;
            }
            o.remove(&(far, victim));
            h.remove(&victim);
        }
        h.insert(k, next[i]);
        o.insert((next[i], k));
    }
    m
}

/// The `cap` pages per shard most referenced in the timed run, fixed.
fn replay_lfu_oracle(r: &Refs, shards: usize, cap: usize) -> Misses {
    let mut counts: Vec<HashMap<Key, u64>> = (0..shards).map(|_| HashMap::new()).collect();
    for &(k, s) in &r.refs[r.timed_from..] {
        *counts[usize::from(s)].entry(k).or_default() += 1;
    }
    let mut m = Misses::default();
    for c in counts {
        let mut v: Vec<(u64, Key)> = c.into_iter().map(|(k, n)| (n, k)).collect();
        v.sort_unstable_by(|a, b| b.cmp(a));
        for &(n, k) in v.iter().skip(cap) {
            m.by_class[class_of(k)] += n;
        }
    }
    m
}

/// How the `today` replay compared with the record.
#[derive(Debug, Default)]
struct TodayCheck {
    gets: u64,
    get_mismatches: u64,
    inserts: u64,
    insert_mismatches: u64,
    shard_mismatches: u64,
    /// Timed misses the record itself holds.
    recorded: Misses,
    /// Timed misses the replay found.
    replayed: Misses,
}

/// The [`Ev`] of a recorded event.
fn ev_of(e: &TraceEvent) -> Ev {
    match e.kind {
        TraceKind::Hit | TraceKind::Miss => Ev::Get {
            key: (e.file, e.index),
            shard: e.shard,
            hit: e.kind == TraceKind::Hit,
        },
        TraceKind::Insert(prio, outcome) => Ev::Insert {
            key: (e.file, e.index),
            shard: e.shard,
            prio,
            outcome,
        },
        TraceKind::EraseFile => Ev::Erase { file: e.file },
        TraceKind::Mark => Ev::Mark,
    }
}

/// Drives the engine's own `BlockCache`, configured as the run's, with the
/// recorded gets and inserts in order, recording it as the engine's was
/// recorded, and compares the two records event by event.
fn replay_today(events: &[Ev], head: &Head, meta_page_share: u8) -> TodayCheck {
    // Sized for the engine's pages, as `BlockCache::for_pages` sizes the
    // engine's (its S3-FIFO ghost is allocated, and charged, at creation).
    let cache: BlockCache<(), Arc<()>> = BlockCache::sized_for(
        head.capacity,
        head.shards as usize,
        head.page_charge,
        meta_page_share,
    );
    let unit = Arc::new(());
    cache.trace_start();
    for e in events {
        match *e {
            Ev::Get { key, .. } => {
                let _ = cache.get(key.0, key.1);
            }
            Ev::Insert { key, prio, .. } => {
                cache.insert_with(key.0, key.1, Arc::clone(&unit), head.page_charge, prio);
            }
            Ev::Erase { file } => {
                cache.erase_files(&[file]);
            }
            Ev::Mark => cache.trace_mark(),
        }
    }
    let ours: Vec<Ev> = cache.trace_take().iter().map(ev_of).collect();
    let mut c = TodayCheck::default();
    if ours.len() != events.len() {
        // Cannot happen: one event per call. Counted as all mismatched.
        c.get_mismatches = u64::MAX;
        return c;
    }
    let mut timed = false;
    for (theirs, ours) in events.iter().zip(&ours) {
        match (*theirs, *ours) {
            (
                Ev::Get {
                    key,
                    shard: s0,
                    hit: h0,
                },
                Ev::Get {
                    shard: s1, hit: h1, ..
                },
            ) => {
                c.gets += 1;
                c.shard_mismatches += u64::from(s0 != s1);
                c.get_mismatches += u64::from(h0 != h1);
                if timed {
                    if !h0 {
                        c.recorded.add(key);
                    }
                    if !h1 {
                        c.replayed.add(key);
                    }
                }
            }
            (
                Ev::Insert {
                    shard: s0,
                    outcome: o0,
                    ..
                },
                Ev::Insert {
                    shard: s1,
                    outcome: o1,
                    ..
                },
            ) => {
                c.inserts += 1;
                c.shard_mismatches += u64::from(s0 != s1);
                c.insert_mismatches += u64::from(o0 != o1);
            }
            (Ev::Mark, Ev::Mark) => timed = true,
            (Ev::Erase { .. }, Ev::Erase { .. }) => {}
            _ => c.get_mismatches += 1,
        }
    }
    c
}

// ---------------------------------------------------------------------------
// Report.

struct Row {
    name: String,
    misses: Misses,
}

struct Args {
    files: Vec<PathBuf>,
    device_rate: f64,
    meta_page_share: u8,
    one_shard: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        files: Vec::new(),
        device_rate: 243_000.0,
        // The engine's.
        meta_page_share: 50,
        one_shard: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(s) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        match s.as_str() {
            "--device-rate" => {
                a.device_rate = val("--device-rate")?
                    .parse()
                    .map_err(|e| format!("--device-rate: {e}"))?;
            }
            "--meta-page-share" => {
                a.meta_page_share = val("--meta-page-share")?
                    .parse()
                    .map_err(|e| format!("--meta-page-share: {e}"))?;
            }
            "--one-shard" => a.one_shard = true,
            f if f.starts_with("--") => return Err(format!("unknown option {f}")),
            f => a.files.push(PathBuf::from(f)),
        }
    }
    if a.files.is_empty() {
        return Err("usage: cache_replay [--device-rate R] \
                    [--meta-page-share P] [--one-shard] FILE..."
            .to_string());
    }
    Ok(a)
}

fn load(path: &Path) -> Result<(Head, Vec<Ev>), String> {
    let mut jpath = path.as_os_str().to_owned();
    jpath.push(".json");
    let head: Head = serde_json::from_slice(
        &fs::read(&jpath).map_err(|e| format!("read {}: {e}", Path::new(&jpath).display()))?,
    )
    .map_err(|e| format!("parse head: {e}"))?;
    let events =
        parse_events(&fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?)?;
    if events.len() as u64 != head.events {
        return Err(format!(
            "{} events, the head says {}",
            events.len(),
            head.events
        ));
    }
    Ok((head, events))
}

fn per_op(n: u64, d: u64) -> f64 {
    if d == 0 { 0.0 } else { n as f64 / d as f64 }
}

fn report(path: &Path, a: &Args) -> Result<String, String> {
    let t = Instant::now();
    let (head, events) = load(path)?;
    let shards = head.shards as usize;
    let cap = (head.shard_capacity / (head.page_charge + head.entry_overhead)) as usize;
    let mut out = String::new();
    let w = &mut out;
    let _ = writeln!(
        w,
        "## {} ({}): {} ops, {} queries, {} readers; {} events; cache {} B, {} shards of {} B = {} pages each ({} pages)",
        head.workload,
        path.display(),
        head.ops,
        head.queries,
        head.readers,
        head.events,
        head.capacity,
        shards,
        head.shard_capacity,
        cap,
        cap * shards
    );

    // What the record holds.
    let mut phase = 0usize;
    let mut gets = [[0u64; 2]; 2];
    let mut inserts: BTreeMap<(usize, String), u64> = BTreeMap::new();
    for e in &events {
        match e {
            Ev::Get { hit, .. } => gets[phase][usize::from(*hit)] += 1,
            Ev::Insert { prio, outcome, .. } => {
                *inserts
                    .entry((phase, format!("{prio:?} -> {outcome:?}")))
                    .or_default() += 1;
            }
            Ev::Mark => phase = 1,
            Ev::Erase { .. } => {}
        }
    }
    for (p, name) in ["warm-up", "run"].iter().enumerate() {
        let _ = writeln!(
            w,
            "- recorded {name}: gets {} (hits {}, misses {})",
            gets[p][0] + gets[p][1],
            gets[p][1],
            gets[p][0]
        );
        for ((ph, k), n) in &inserts {
            if *ph == p {
                let _ = writeln!(w, "  - insert {k}: {n}");
            }
        }
    }

    // Validation.
    let today = replay_today(&events, &head, a.meta_page_share);
    let rec = today.recorded.total();
    let rep = today.replayed.total();
    let _ = writeln!(
        w,
        "- validation: replay of today's policy: {} gets, {} hit/miss mismatches; {} inserts, {} outcome mismatches; {} shard mismatches",
        today.gets,
        today.get_mismatches,
        today.inserts,
        today.insert_mismatches,
        today.shard_mismatches
    );
    let _ = writeln!(
        w,
        "- validation: timed misses recorded {rec}, replayed {rep} ({:+.4}%); the run's query_read_ops {} (recorded misses {:+.4}% from it)",
        100.0 * (rep as f64 - rec as f64) / rec.max(1) as f64,
        head.query_read_ops,
        100.0 * (rec as f64 - head.query_read_ops as f64) / head.query_read_ops.max(1) as f64
    );

    // Policies.
    let r = refs_of(&events);
    let mut rows = vec![Row {
        name: "today (replayed)".to_string(),
        misses: today.replayed,
    }];
    type Make = Box<dyn Fn(usize) -> Box<dyn Policy>>;
    let makes: Vec<(&'static str, Make)> = vec![
        ("lru", Box::new(|c| Box::new(Lru::new(c)))),
        ("s3fifo", Box::new(|c| Box::new(S3Fifo::new(c, 1)))),
        ("s3fifo-1", Box::new(|c| Box::new(S3Fifo::new(c, 0)))),
        ("wtinylfu", Box::new(|c| Box::new(WTinyLfu::new(c, 1)))),
        ("wtinylfu-20", Box::new(|c| Box::new(WTinyLfu::new(c, 20)))),
        ("arc", Box::new(|c| Box::new(Arc_::new(c)))),
    ];
    // The same policies over the engine's shards, then (with
    // `--one-shard`) over one shard of every shard's pages: what the
    // sharding itself costs.
    let one = Refs {
        refs: r.refs.iter().map(|&(k, _)| (k, 0)).collect(),
        timed_from: r.timed_from,
    };
    let shapes: Vec<(&Refs, usize, usize, &str)> = if a.one_shard {
        vec![(&r, shards, cap, ""), (&one, 1, cap * shards, " (1 shard)")]
    } else {
        vec![(&r, shards, cap, "")]
    };
    for (r, shards, cap, tag) in shapes {
        for (name, make) in &makes {
            rows.push(Row {
                name: format!("{name}{tag}"),
                misses: replay_policy(r, shards, cap, make.as_ref()),
            });
        }
        rows.push(Row {
            name: format!("lfu-oracle{tag}"),
            misses: replay_lfu_oracle(r, shards, cap),
        });
        rows.push(Row {
            name: format!("belady-forced{tag}"),
            misses: replay_belady(r, shards, cap, false),
        });
        rows.push(Row {
            name: format!("belady{tag}"),
            misses: replay_belady(r, shards, cap, true),
        });
    }
    let base = today.replayed.total();
    let _ = writeln!(
        w,
        "\n| policy | timed misses | reads/op | reads/query | vs today | metadata misses | data misses | ops/s at {:.0}K reads/s |",
        a.device_rate / 1000.0
    );
    let _ = writeln!(w, "|---|---:|---:|---:|---:|---:|---:|---:|");
    for row in &rows {
        let m = row.misses.total();
        let rpo = per_op(m, head.ops);
        let _ = writeln!(
            w,
            "| {} | {} | {:.4} | {:.4} | {:+.2}% | {} | {} | {} |",
            row.name,
            m,
            rpo,
            per_op(m, head.queries),
            100.0 * (m as f64 - base as f64) / base.max(1) as f64,
            row.misses.meta(),
            m - row.misses.meta(),
            if rpo > 0.0 {
                format!("{:.0}", a.device_rate / rpo)
            } else {
                "-".to_string()
            }
        );
    }
    let classes: Vec<String> = CLASS_NAMES
        .iter()
        .zip(today.replayed.by_class)
        .map(|(name, n)| format!("{name} {n}"))
        .collect();
    let _ = writeln!(
        w,
        "\ntoday's timed misses by class: {}; replay wall {:.1} s",
        classes.join(", "),
        t.elapsed().as_secs_f64()
    );
    Ok(out)
}

fn main() -> ExitCode {
    let a = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("cache_replay: {e}");
            return ExitCode::from(2);
        }
    };
    for f in &a.files {
        match report(f, &a) {
            Ok(s) => println!("{s}"),
            Err(e) => {
                eprintln!("cache_replay: {}: {e}", f.display());
                return ExitCode::FAILURE;
            }
        }
    }
    ExitCode::SUCCESS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic skewed reference string over `pages` pages.
    fn refs(n: usize, pages: u64, seed: u64) -> Vec<Key> {
        let mut x = seed | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                // Square a uniform draw: low pages are hotter.
                let u = (x % 10_000) as f64 / 10_000.0;
                let p = (u * u * pages as f64) as u64;
                (1, p << 2)
            })
            .collect()
    }

    fn one_shard(keys: &[Key]) -> Refs {
        Refs {
            refs: keys.iter().map(|&k| (k, 0)).collect(),
            timed_from: 0,
        }
    }

    /// The second word of each kind of cache key, as the engine makes it for page 7.
    #[test]
    fn the_class_is_that_of_the_cache_key() {
        let words = [
            ("index", 7 << 2 | 2),
            ("filter", 7 << 2 | 3),
            ("block", 1 << 62 | 7 << 4 | 15),
            ("piece", 1 << 63 | 7 << 12 | 4095),
            ("value", 3 << 62 | 7),
            ("keys", 3 << 62 | 1 << 32 | 7),
        ];
        let mut m = Misses::default();
        for (name, w) in words {
            assert_eq!(CLASS_NAMES[class_of((1, w))], name);
            m.add((1, w));
        }
        assert_eq!((m.meta(), m.total()), (2, 6));
    }

    #[test]
    fn lru_evicts_the_least_recent() {
        let mut p = Lru::new(2);
        let (a, b, c) = ((1, 0), (1, 4), (1, 8));
        assert!(!p.access(a));
        assert!(!p.access(b));
        assert!(p.access(a));
        assert!(!p.access(c)); // evicts b
        assert!(p.access(a));
        assert!(!p.access(b));
    }

    #[test]
    fn belady_bounds_every_policy_and_bypass_helps() {
        for seed in 1..6 {
            let keys = refs(20_000, 400, seed);
            let r = one_shard(&keys);
            for cap in [1, 7, 40, 121] {
                let opt = replay_belady(&r, 1, cap, true).total();
                let min = replay_belady(&r, 1, cap, false).total();
                assert!(opt <= min, "seed {seed} cap {cap}");
                type Make = Box<dyn Fn(usize) -> Box<dyn Policy>>;
                let makes: Vec<Make> = vec![
                    Box::new(|c| Box::new(Lru::new(c))),
                    Box::new(|c| Box::new(S3Fifo::new(c, 1))),
                    Box::new(|c| Box::new(S3Fifo::new(c, 0))),
                    Box::new(|c| Box::new(WTinyLfu::new(c, 1))),
                    Box::new(|c| Box::new(Arc_::new(c))),
                ];
                for m in &makes {
                    let got = replay_policy(&r, 1, cap, m.as_ref()).total();
                    assert!(opt <= got, "seed {seed} cap {cap}: opt {opt} > {got}");
                }
            }
        }
    }

    #[test]
    fn policies_hold_at_most_their_capacity_and_hit_a_small_set() {
        // A working set that fits is all hits after the first pass.
        let keys: Vec<Key> = (0..10u64).cycle().take(200).map(|p| (3, p << 2)).collect();
        type Make = Box<dyn Fn(usize) -> Box<dyn Policy>>;
        let makes: Vec<Make> = vec![
            Box::new(|c| Box::new(Lru::new(c))),
            Box::new(|c| Box::new(S3Fifo::new(c, 1))),
            Box::new(|c| Box::new(WTinyLfu::new(c, 1))),
            Box::new(|c| Box::new(Arc_::new(c))),
        ];
        for m in &makes {
            let mut p = m(16);
            let mut misses = 0;
            for &k in &keys {
                if !p.access(k) {
                    misses += 1;
                }
                assert!(p.len() <= 16);
            }
            // TinyLFU may refuse a few one-hit pages at first; all settle.
            assert!(misses <= 20, "{misses} misses");
        }
    }

    /// The recorder and the `today` replay agree on a run of gets and inserts
    /// at mixed priorities over several shards, driven the engine's way (get,
    /// and insert on a miss). The metadata may fill a shard: only then is an insert
    /// of another class bypassed.
    #[test]
    fn today_replays_a_recorded_trace_exactly() {
        let charge = 4160;
        let cache: BlockCache<(), Arc<()>> = BlockCache::with_meta_page_share(1 << 20, 4, 100);
        let unit = Arc::new(());
        cache.trace_start();
        let keys = refs(30_000, 3_000, 7);
        for (i, &(f, w)) in keys.iter().enumerate() {
            if i == 5_000 {
                cache.trace_mark();
            }
            let class = (i % 7) as u64 % 4;
            let key = (f, w | class);
            if cache.get(key.0, key.1).is_none() {
                let prio = match i % 5 {
                    0 | 1 => Priority::Low,
                    2 => Priority::Meta,
                    _ => Priority::Normal,
                };
                cache.insert_with(key.0, key.1, Arc::clone(&unit), charge, prio);
            }
        }
        let recorded = cache.trace_take();
        assert!(cache.trace_take().is_empty());
        // Through the file format.
        let mut bytes = Vec::new();
        let code = |p: Priority| match p {
            Priority::Normal => 1u8,
            Priority::Low => 2,
            Priority::Meta => 3,
        };
        for e in &recorded {
            let (k, p, o, a) = match e.kind {
                TraceKind::Hit => (0, 0, 0, 0),
                TraceKind::Miss => (1, 0, 0, 0),
                TraceKind::Insert(p, o) => match o {
                    InsertOutcome::Admitted(a) => (2, code(p), 0, code(a)),
                    InsertOutcome::Held => (2, code(p), 1, 0),
                    InsertOutcome::Bypassed => (2, code(p), 2, 0),
                    InsertOutcome::TooLarge => (2, code(p), 3, 0),
                },
                TraceKind::EraseFile => (3, 0, 0, 0),
                TraceKind::Mark => (4, 0, 0, 0),
            };
            bytes.extend_from_slice(&e.file.to_le_bytes());
            bytes.extend_from_slice(&e.index.to_le_bytes());
            bytes.extend_from_slice(&e.shard.to_le_bytes());
            bytes.extend_from_slice(&[k, p, o, a, 0, 0]);
        }
        let events = parse_events(&bytes).expect("parses");
        let head = Head {
            workload: "test".into(),
            ops: 25_000,
            queries: 25_000,
            query_read_ops: 0,
            readers: 1,
            capacity: 1 << 20,
            shards: 4,
            shard_capacity: cache.shard_capacity(),
            page_charge: charge,
            entry_overhead: gluon_storage::cache::ENTRY_OVERHEAD,
            events: events.len() as u64,
        };
        let c = replay_today(&events, &head, 100);
        assert_eq!(c.get_mismatches, 0);
        assert_eq!(c.insert_mismatches, 0);
        assert_eq!(c.shard_mismatches, 0);
        assert_eq!(c.recorded, c.replayed);
        assert!(c.recorded.total() > 1_000);
        let outcomes: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                Ev::Insert { outcome, .. } => Some(*outcome),
                _ => None,
            })
            .collect();
        assert!(
            outcomes.contains(&InsertOutcome::Bypassed),
            "the mix bypasses"
        );
        assert!(
            outcomes
                .iter()
                .any(|o| matches!(o, InsertOutcome::Admitted(Priority::Meta)))
        );
    }
}
