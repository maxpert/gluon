//! Shared helpers: YCSB C's block requests, the replay of the real
//! `BlockCache` over a trace, simple models of CLOCK and S3-FIFO to compare it
//! with, and the cases that both `s3fifo_replay.rs` and `s3fifo_canary.rs` run.

#![allow(dead_code)]

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

use gluon_storage::cache::{BlockCache, PAGE_CHARGE, Priority};
use gluon_storage::fs::SimRng;

/// The YCSB C cache: 8 MiB in 16 shards of 512 KiB (121 pages each), the
/// default shares (100 for frames, `meta_page_share` 50).
pub const H2H_CAPACITY: u64 = 8 << 20;
pub const H2H_SHARDS: usize = 16;
/// Pages that fit one 512 KiB shard, entry overhead included.
pub const SHARD_PAGES: usize = 121;

type Key = (u64, u64);

/// Every get's key, and where the timed run starts.
pub struct Trace {
    pub keys: Vec<Key>,
    pub timed_from: usize,
}

/// YCSB C: 1M keys, 32 to a page.
pub const YCSB_KEYS: u64 = 1_000_000;
pub const YCSB_PAGES: u64 = YCSB_KEYS / 32;
pub const YCSB_GETS: usize = 600_000;
const YCSB_SEED: u64 = 1;

/// The block requests of YCSB C: one pass over all pages, then gets of keys
/// drawn Zipf 0.99 (YCSB's `ZipfianGenerator`), the ranks scattered over the
/// key space by FNV-1a as YCSB does. The same requests on every call.
pub fn ycsb_c() -> Trace {
    const THETA: f64 = 0.99;
    let n = YCSB_KEYS as f64;
    let zeta2 = 1.0 + 0.5f64.powf(THETA);
    let zetan: f64 = (1..=YCSB_KEYS).map(|i| (i as f64).powf(-THETA)).sum();
    let eta = (1.0 - (2.0 / n).powf(1.0 - THETA)) / (1.0 - zeta2 / zetan);
    let mut rng = SimRng::new(YCSB_SEED);
    let mut page = || {
        let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let rank = if u * zetan < 1.0 {
            0
        } else if u * zetan < zeta2 {
            1
        } else {
            (n * (eta * u - eta + 1.0).powf(1.0 / (1.0 - THETA))) as u64
        };
        let hash = rank
            .to_le_bytes()
            .iter()
            .fold(0xCBF2_9CE4_8422_2325, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3)
            });
        hash % YCSB_KEYS / 32
    };
    let mut keys: Vec<Key> = (0..YCSB_PAGES).map(|p| (1, p << 2)).collect();
    keys.extend((0..YCSB_GETS).map(|_| (1, page() << 2)));
    Trace {
        keys,
        timed_from: YCSB_PAGES as usize,
    }
}

// ---------------------------------------------------------------------------
// The models: one shard of `cap` pages; `access` says whether the page was held
// and admits it if not.

pub trait Model {
    fn access(&mut self, k: Key) -> bool;
}

/// CLOCK: a FIFO in which a page hit since its last turn gets another.
pub struct Clock {
    cap: usize,
    queue: VecDeque<Key>,
    hit: HashMap<Key, bool>,
}

impl Clock {
    pub fn new(cap: usize) -> Clock {
        Clock {
            cap,
            queue: VecDeque::new(),
            hit: HashMap::new(),
        }
    }
}

impl Model for Clock {
    fn access(&mut self, k: Key) -> bool {
        if let Some(h) = self.hit.get_mut(&k) {
            *h = true;
            return true;
        }
        while self.queue.len() >= self.cap {
            let t = self.queue.pop_front().expect("a full queue");
            if std::mem::take(self.hit.get_mut(&t).expect("a held page")) {
                self.queue.push_back(t);
            } else {
                self.hit.remove(&t);
            }
        }
        self.queue.push_back(k);
        self.hit.insert(k, false);
        false
    }
}

/// S3-FIFO (Yang et al., SOSP 2023): 10% small, 90% main, a ghost the size of
/// main. A page leaves small for main when its count is above `threshold`: 1
/// in the paper, 0 in `BlockCache`. The ghost takes no room here.
pub struct S3Fifo {
    cap: usize,
    main_cap: usize,
    threshold: u8,
    small: VecDeque<Key>,
    main: VecDeque<Key>,
    ghost: VecDeque<Key>,
    freq: HashMap<Key, u8>,
}

impl S3Fifo {
    pub fn new(cap: usize, threshold: u8) -> S3Fifo {
        S3Fifo {
            cap,
            main_cap: cap - cap / 10,
            threshold,
            small: VecDeque::new(),
            main: VecDeque::new(),
            ghost: VecDeque::new(),
            freq: HashMap::new(),
        }
    }

    fn evict_small(&mut self) {
        while let Some(t) = self.small.pop_front() {
            if self.freq[&t] > self.threshold {
                self.main.push_back(t);
                if self.main.len() >= self.main_cap {
                    self.evict_main();
                }
            } else {
                self.freq.remove(&t);
                self.ghost.push_back(t);
                if self.ghost.len() > self.main_cap {
                    self.ghost.pop_front();
                }
                return;
            }
        }
    }

    fn evict_main(&mut self) {
        while let Some(t) = self.main.pop_front() {
            let f = self.freq.get_mut(&t).expect("a held page");
            if *f == 0 {
                self.freq.remove(&t);
                return;
            }
            *f -= 1;
            self.main.push_back(t);
        }
    }
}

impl Model for S3Fifo {
    fn access(&mut self, k: Key) -> bool {
        if let Some(f) = self.freq.get_mut(&k) {
            *f = (*f + 1).min(3);
            return true;
        }
        while self.small.len() + self.main.len() >= self.cap {
            if self.small.len() >= self.cap - self.main_cap || self.main.is_empty() {
                self.evict_small();
            } else {
                self.evict_main();
            }
        }
        if let Some(i) = self.ghost.iter().position(|g| *g == k) {
            self.ghost.remove(i);
            self.main.push_back(k);
        } else {
            self.small.push_back(k);
        }
        self.freq.insert(k, 0);
        false
    }
}

/// The timed misses of a model over `t`, its keys on the shards of `cache`.
pub fn model_misses<M: Model>(cache: &ReplayCache, t: &Trace, make: impl Fn() -> M) -> u64 {
    let mut shards: Vec<M> = (0..cache.shards()).map(|_| make()).collect();
    let mut misses = 0;
    for (i, &(f, k)) in t.keys.iter().enumerate() {
        if !shards[cache.shard_of(f, k)].access((f, k)) && i >= t.timed_from {
            misses += 1;
        }
    }
    misses
}

/// The value the replay caches: the policy is all that is measured.
pub type ReplayCache = BlockCache<(), Arc<()>>;

/// Replays `t` through `cache` as the engine reads: get each key, and on
/// a miss insert it `Normal` at `PAGE_CHARGE`. Returns the timed run's
/// misses.
pub fn replay(cache: &ReplayCache, t: &Trace) -> u64 {
    let unit = Arc::new(());
    let mut misses = 0u64;
    for (i, &(f, k)) in t.keys.iter().enumerate() {
        if cache.get(f, k).is_none() {
            if i >= t.timed_from {
                misses += 1;
            }
            cache.insert_with(f, k, Arc::clone(&unit), PAGE_CHARGE, Priority::Normal);
        }
    }
    misses
}

/// The YCSB C cache, made as the engine's (16 shards, default shares).
pub fn h2h_cache() -> ReplayCache {
    let c = ReplayCache::with_shards(H2H_CAPACITY, H2H_SHARDS);
    assert_eq!(c.shards(), H2H_SHARDS);
    assert_eq!(c.shard_capacity(), 512 << 10);
    c
}

// ---------------------------------------------------------------------------
// Case (a): YCSB C.

/// [`Clock`]'s misses on [`ycsb_c`]: the baseline S3-FIFO must beat.
pub const C_OLD_MISSES: u64 = 311_494;
/// [`S3Fifo`]'s with threshold 1.
pub const C_S3FIFO_MODEL: u64 = 273_496;
/// [`S3Fifo`]'s with threshold 0.
pub const C_S3FIFO_1_MODEL: u64 = 274_155;

/// Checks the misses of the real cache on [`ycsb_c`] against the limits: at
/// most the `s3fifo` model + 1%, and at most 0.90 × CLOCK's.
pub fn check_c_gate(misses: u64) -> Result<(), String> {
    let model_gate = C_S3FIFO_MODEL * 101 / 100;
    let old_gate = C_OLD_MISSES * 9 / 10;
    let pct = |m: u64, base: u64| 100.0 * (m as f64 - base as f64) / base as f64;
    if misses > model_gate || misses > old_gate {
        return Err(format!(
            "YCSB C replay: {misses} timed misses ({:+.2}% vs CLOCK's {C_OLD_MISSES}, {:+.2}% vs \
             the s3fifo model's {C_S3FIFO_MODEL}); limits: at most {model_gate} (model + 1%) and \
             at most {old_gate} (0.90 x CLOCK)",
            pct(misses, C_OLD_MISSES),
            pct(misses, C_S3FIFO_MODEL),
        ));
    }
    Ok(())
}

/// Case (a): [`ycsb_c`] through the cache meets the limits; then the shards' S3-FIFO state is consistent.
pub fn ycsb_c_case() {
    let t = ycsb_c();
    let c = h2h_cache();
    let misses = replay(&c, &t);
    if let Err(e) = check_c_gate(misses) {
        panic!("{e}");
    }
    check_shards(&c, "after the YCSB C replay");
}

// ---------------------------------------------------------------------------
// Case (b): a hot set through a stream of one-hit pages.

/// One shard of that cache (512 KiB, 121 pages).
pub const HOT_CAPACITY: u64 = 512 << 10;
/// Hot pages: about 40% of the shard.
pub const HOT_PAGES: u64 = 48;
/// Rounds of the timed run.
pub const HOT_ROUNDS: u64 = 50;
/// One-hit pages after each hot page's get.
pub const HOT_FRESH: u64 = 5;

/// The trace: a warm-up of 3 gets of each hot page (file 1, page `h`),
/// then `HOT_ROUNDS` rounds that each get every hot page once (in the
/// order `(7j + r) mod 48`), each followed by `HOT_FRESH` gets of pages
/// never seen before (file 2). A hot page's reuse distance is 288 gets,
/// over twice the shard's 121 pages; the ghost remembers about 109.
pub fn hot_set_trace() -> Trace {
    let mut keys = Vec::new();
    for h in 0..HOT_PAGES {
        for _ in 0..3 {
            keys.push((1, h << 2));
        }
    }
    let timed_from = keys.len();
    let mut n = 0u64;
    for r in 0..HOT_ROUNDS {
        for j in 0..HOT_PAGES {
            keys.push((1, ((7 * j + r) % HOT_PAGES) << 2));
            for _ in 0..HOT_FRESH {
                keys.push((2, n << 2));
                n += 1;
            }
        }
    }
    Trace { keys, timed_from }
}

/// The timed one-hit pages: compulsory misses under any policy.
pub const HOT_COMPULSORY: u64 = HOT_ROUNDS * HOT_PAGES * HOT_FRESH;
/// [`S3Fifo`]'s misses on this trace, with either threshold: 12,000, the compulsory misses alone. With promotion out of
/// the small FIFO removed (the canary `S3fifoNeverPromotes`) the model gives
/// 13,350.
pub const HOT_S3FIFO_MODEL: u64 = 12_000;
/// [`Clock`]'s misses on this trace: 14,365 (of the 2,400 timed hot gets, 2,365
/// miss).
pub const HOT_OLD_MISSES: u64 = 14_365;

pub fn check_hot_gate(misses: u64) -> Result<(), String> {
    let model_gate = HOT_S3FIFO_MODEL * 101 / 100;
    let old_gate = HOT_OLD_MISSES * 9 / 10;
    if misses > model_gate || misses > old_gate {
        return Err(format!(
            "hot set replay: {misses} timed misses ({} of them one-hit pages); CLOCK's \
             {HOT_OLD_MISSES}, the s3fifo model {HOT_S3FIFO_MODEL}; limits: at most {model_gate} \
             (model + 1%) and at most {old_gate} (0.90 x CLOCK)",
            HOT_COMPULSORY
        ));
    }
    Ok(())
}

/// Case (b).
pub fn hot_set_case() {
    let t = hot_set_trace();
    let c = ReplayCache::with_shards(HOT_CAPACITY, 1);
    let misses = replay(&c, &t);
    if let Err(e) = check_hot_gate(misses) {
        panic!("{e}");
    }
    check_shards(&c, "after the hot set replay");
}

/// With only `Normal` entries held: every entry is on a queue, the queues'
/// charges are the usage, and each shard's entries and ghost fit its
/// capacity.
pub fn check_shards(c: &ReplayCache, ctx: &str) {
    let (mut entries, mut bytes) = (0u64, 0u64);
    for s in 0..c.shards() {
        let st = c.s3fifo_stats(s);
        entries += st.small_entries + st.main_entries;
        bytes += st.small_bytes + st.main_bytes;
        assert!(
            st.small_bytes + st.main_bytes + st.ghost_bytes <= c.shard_capacity(),
            "{ctx}: shard {s}: entries {} B + ghost {} B above the shard's {} B: {st:?}",
            st.small_bytes + st.main_bytes,
            st.ghost_bytes,
            c.shard_capacity()
        );
        assert!(
            st.ghost_bytes >= 16 * st.ghost_entries,
            "{ctx}: shard {s}: the ghost's {} keys charged {} B, under 16 B a key: {st:?}",
            st.ghost_entries,
            st.ghost_bytes
        );
    }
    assert_eq!(entries, c.entries(), "{ctx}: entries on the queues");
    assert_eq!(bytes, c.usage(), "{ctx}: the queues' charge");
}

/// The text of a caught panic.
pub fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = e.downcast_ref::<String>() {
        s.clone()
    } else if let Some(s) = e.downcast_ref::<&str>() {
        (*s).to_string()
    } else {
        "a panic without a message".to_string()
    }
}
