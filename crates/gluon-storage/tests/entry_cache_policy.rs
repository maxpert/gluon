//! Slice 051, acceptance 1-4, 6 and the entry-cache canaries of 8 (design
//! 04 §4.5, amendments of 2026-12-14), on the unit API.
//!
//! - **A, borrow.** In `EntryCache::fill`, a fill goes to ring M when it
//!   is a ghost hit, or when ring S cannot place it without evicting and
//!   ring M can. A borrowed entry enters M at frequency 0; M's tail walk
//!   evicts it unless it is hit. `ghost_hits` counts only real ghost hits.
//!   Once M is full the rule is today's S3-FIFO.
//! - **B2, absent on ghost.** An absent key's first miss records only its
//!   ghost fingerprint; a ghost hit (its second miss) fills it straight to
//!   M. Value fills are unchanged.
//!
//! Tests 1-3 run on one 4 MiB stripe (`with_stripes(4 MiB, 1024, 1)`) so
//! ring sizes are known, with 152-byte entries (a 16-byte key and a
//! 100-byte value: `align8(32 + 16 + 100)`), the design's worked example.
//! Keys are `key_hash` of their bytes, as in the `Db`. Where a test fills
//! both rings, its keys are picked so that no bucket gets more than 16 of
//! them: a full bucket replaces an entry (§4.5 "Bucket full"), which is
//! not what these tests are about.
//!
//! Test 4 is the hit-rate guard: counters only, no timing. YCSB's
//! scrambled zipfian (constant 0.99, ranks scrambled with FNV-1a, as
//! `entry_cache_bench.rs`) over 1M keys, 60K gets on a 4 MiB cache with
//! the default stripes (`EntryCache::new`: 8 stripes at 4 MiB on any
//! machine with 2 cores or more), on the unit API: a miss fills. Misses
//! must be at most 1.01 x the distinct keys, and at most those of a plain
//! LRU of the same bytes at 225 bytes per entry (RocksDB's row-cache
//! charge for the same entry, from the diagnosis). Seeds:
//! `GLUON_EC_POLICY_SEEDS` (default 2), `GLUON_EC_POLICY_SEED=n` replays
//! one; a failure names its seed.
//!
//! # Canaries (acceptance 8)
//!
//! Built with `RUSTFLAGS='--cfg gluon_canary'` (in a target directory of
//! its own), each planted bug must fail the named tests, which pass with
//! nothing planted:
//!
//! | Planted (`entry_cache::Canary`) | Must fail |
//! |---|---|
//! | `NoBorrow`: a fill never borrows M (today's rule) | test 1, test 4 |
//! | `FillAbsentOnFirstMiss`: an absent first miss fills ring S, as before slice 051 | test 6 |
//! | `AbsentGhostPassesValue`: a value fill that finds an absent miss's fingerprint is a ghost hit (to M) | `a_value_fill_after_an_absent_miss_goes_to_probation` |
//!
//! ```sh
//! scripts/heavy cargo test -p gluon-storage --release --test entry_cache_policy
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test entry_cache_policy
//! ```

mod entry_cache_util;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::panic::{AssertUnwindSafe, catch_unwind};

use entry_cache_util::{panic_text, seeds};
use gluon_storage::entry_cache::{EntryCache, Fill, Ring, State, bucket_of, entry_bytes};
use gluon_storage::fs::SimRng;
use gluon_storage::key::key_hash;

const MIB: u64 = 1 << 20;
const KLEN: usize = 16;
const VLEN: usize = 100;
/// `align8(32 + 16 + 100)`.
const ENTRY: u64 = 152;
const SEQ: u64 = 100;

fn one_stripe() -> EntryCache {
    EntryCache::with_stripes(4 * MIB, 1024, 1).expect("4 MiB cache, one stripe")
}

/// A 16-byte key: a 4-byte tag and 12 digits.
fn key(tag: &str, i: u64) -> Vec<u8> {
    assert_eq!(tag.len(), 4);
    let k = format!("{tag}{i:012}").into_bytes();
    assert_eq!(k.len(), KLEN);
    k
}

fn val(i: u64) -> Vec<u8> {
    let mut v = i.to_le_bytes().to_vec();
    v.resize(VLEN, b'.');
    v
}

fn show(k: &[u8]) -> String {
    String::from_utf8_lossy(k).into_owned()
}

/// Fills `k` with a value; asserts it went live.
fn fill(c: &EntryCache, k: &[u8], i: u64) {
    let f = c.fill(key_hash(k), k, Some(&val(i)), SEQ, SEQ);
    assert_eq!(f, Fill::Live, "fill {}", show(k));
}

fn hit(c: &EntryCache, k: &[u8], i: u64) {
    assert_eq!(
        c.get(key_hash(k), k, SEQ),
        Some(Some(val(i))),
        "hit {}",
        show(k)
    );
}

fn ring(c: &EntryCache, k: &[u8]) -> Option<Ring> {
    c.peek(key_hash(k), k).map(|v| v.ring)
}

/// Entries of 152 bytes each ring of the one stripe holds.
fn per_ring(c: &EntryCache) -> (u64, u64) {
    assert_eq!(entry_bytes(KLEN, VLEN), ENTRY);
    let l = c.layout();
    assert_eq!(l.stripes, 1);
    (l.ring_s_bytes / ENTRY, l.ring_m_bytes / ENTRY)
}

/// Keys `tag…` in order, skipping any whose bucket already holds 16 of the
/// keys picked (one stripe, so the bucket is `bucket_of(h, buckets)`).
struct Picker {
    tag: &'static str,
    next: u64,
    buckets: u64,
    count: HashMap<u64, u32>,
}

impl Picker {
    fn new(c: &EntryCache, tag: &'static str) -> Picker {
        Picker {
            tag,
            next: 0,
            buckets: c.layout().buckets,
            count: HashMap::new(),
        }
    }

    /// The next key and its number (for its value).
    fn pick(&mut self) -> (Vec<u8>, u64) {
        loop {
            let i = self.next;
            self.next += 1;
            let k = key(self.tag, i);
            let b = bucket_of(key_hash(&k), self.buckets);
            let n = self.count.entry(b).or_default();
            if *n < 16 {
                *n += 1;
                return (k, i);
            }
        }
    }
}

/// Fills `count` never-hit keys from `p`; returns them in fill order.
fn fill_never_hit(c: &EntryCache, p: &mut Picker, count: u64) -> Vec<(Vec<u8>, u64)> {
    (0..count)
        .map(|_| {
            let (k, i) = p.pick();
            fill(c, &k, i);
            (k, i)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 1. A cold cache evicts nothing until both rings are full

/// Acceptance 1: never-hit 152-byte entries up to `ring_s + ring_m - 152`
/// bytes evict nothing: S takes what it can place, the rest borrows M.
#[test]
fn a_cold_cache_evicts_nothing_until_both_rings_are_full() {
    let c = one_stripe();
    let l = c.layout();
    let count = (l.ring_s_bytes + l.ring_m_bytes - ENTRY) / ENTRY;
    let (ns, nm) = per_ring(&c);
    assert!(count <= ns + nm, "fixture: {count} entries fit {ns} + {nm}");
    let mut p = Picker::new(&c, "cold");
    let keys = fill_never_hit(&c, &mut p, count);
    let st = c.stats();
    assert_eq!(
        st.evictions, 0,
        "{count} entries of 152 bytes fit rings of {} + {} bytes: nothing may be evicted \
         while M has room (§4.5 amendment): {st:?}",
        l.ring_s_bytes, l.ring_m_bytes
    );
    assert_eq!(st.fills, count, "{st:?}");
    assert_eq!(st.entries, st.fills, "every fill stays linked: {st:?}");
    assert_eq!(st.ghost_hits, 0, "a borrow is not a ghost hit: {st:?}");
    assert_eq!(st.promotions, 0, "nothing was hit: {st:?}");
    let mut in_m = 0;
    for (k, _) in &keys {
        let v = c
            .peek(key_hash(k), k)
            .unwrap_or_else(|| panic!("{} is resident", show(k)));
        assert_eq!(v.state, State::Live, "{}", show(k));
        if v.ring == Ring::M {
            in_m += 1;
            assert_eq!(v.freq, 0, "a borrowed entry enters M at frequency 0");
        }
    }
    // S holds what it can place; the rest is in M.
    assert_eq!(in_m, count - ns, "S holds {ns} entries, M the rest");
    // The first `ns` went to S (it had room), the rest to M.
    for (j, (k, _)) in keys.iter().enumerate() {
        let want = if (j as u64) < ns { Ring::S } else { Ring::M };
        assert_eq!(ring(&c, k), Some(want), "fill {j} of {count}: {}", show(k));
    }
}

// ---------------------------------------------------------------------------
// 2. After M fills, new entries go to probation

/// Acceptance 2: once both rings are full, a new key goes to S (evicting
/// S's tail into the ghost set), and refilling that evicted cold key is a
/// ghost hit that goes to M.
#[test]
fn after_main_fills_new_entries_go_to_probation() {
    let c = one_stripe();
    let (ns, nm) = per_ring(&c);
    let mut p = Picker::new(&c, "full");
    let keys = fill_never_hit(&c, &mut p, ns + nm);
    let st = c.stats();
    assert_eq!(
        (st.evictions, st.entries),
        (0, ns + nm),
        "both rings take {ns} + {nm} entries of 152 bytes without evicting: {st:?}"
    );
    let (oldest, oldest_i) = keys[0].clone();
    assert_eq!(ring(&c, &oldest), Some(Ring::S), "the first fill went to S");
    assert_eq!(
        ring(&c, &keys[ns as usize].0),
        Some(Ring::M),
        "the first fill past S borrowed M"
    );

    // Both rings are full: a new key goes to probation.
    let (x, xi) = p.pick();
    fill(&c, &x, xi);
    let v = c.peek(key_hash(&x), &x).expect("the new key is linked");
    assert_eq!(
        (v.ring, v.freq, v.state),
        (Ring::S, 0, State::Live),
        "once M is full a new entry goes to S (§4.5)"
    );
    let st = c.stats();
    assert_eq!(st.evictions, 1, "S evicted its tail for it: {st:?}");
    assert_eq!(
        ring(&c, &oldest),
        None,
        "S's tail, the oldest cold entry, was evicted"
    );
    assert_eq!(st.ghost_hits, 0, "{st:?}");

    // The evicted cold key's fingerprint is in the ghost set: its refill
    // goes straight to M.
    fill(&c, &oldest, oldest_i);
    let st = c.stats();
    assert_eq!(st.ghost_hits, 1, "a real ghost hit: {st:?}");
    assert_eq!(
        ring(&c, &oldest),
        Some(Ring::M),
        "a ghost hit goes straight to M"
    );
    assert_eq!(ring(&c, &x), Some(Ring::S), "the new key stays in S");
}

// ---------------------------------------------------------------------------
// 3. Borrowed entries in M are evicted unless hit

/// Ring M allocations so far: promotions from S and ghost hits.
fn m_allocs(c: &EntryCache) -> u64 {
    let s = c.stats();
    s.promotions + s.ghost_hits
}

/// Acceptance 3: fill M by borrowing, hit every other borrowed entry, then
/// push M's tail over the borrowed entries (promotions of new hit keys):
/// the hit half survives (moved to M's head), the rest is evicted.
#[test]
fn borrowed_entries_in_main_are_evicted_unless_hit() {
    let c = one_stripe();
    let (ns, nm) = per_ring(&c);
    assert!(nm > 2000, "ring M holds {nm} entries of 152 bytes");
    let mut p = Picker::new(&c, "borr");
    let keys = fill_never_hit(&c, &mut p, ns + nm);
    let borrowed = &keys[ns as usize..];
    for (j, (k, _)) in borrowed.iter().enumerate() {
        let v = c
            .peek(key_hash(k), k)
            .unwrap_or_else(|| panic!("borrowed {j}: {} is resident", show(k)));
        assert_eq!(
            (v.ring, v.freq),
            (Ring::M, 0),
            "borrowed {j}: a fill past S enters M at frequency 0"
        );
    }
    for (k, i) in borrowed.iter().step_by(2) {
        hit(&c, k, *i);
    }
    assert_eq!(c.stats().evictions, 0);

    // Overflow: new keys, each hit once in S, so each is promoted to M when
    // S's tail reaches it. Each promotion makes M's tail walk on: it moves
    // a hit entry to M's head and evicts an unhit one. About nm / 2
    // allocations take the walk over every borrowed entry once; stop a few
    // short so that no hit entry is reached a second time.
    let target = nm / 2 - 8;
    let mut q = 0u64;
    while m_allocs(&c) < target {
        let k = key("ovfl", q);
        // A bucket full of M entries drops the fill; that is fine here.
        let f = c.fill(key_hash(&k), &k, Some(&val(q)), SEQ, SEQ);
        assert!(matches!(f, Fill::Live | Fill::Dropped), "{f:?}");
        if f == Fill::Live {
            hit(&c, &k, q);
        }
        q += 1;
        assert!(
            q < 4 * (ns + nm),
            "ring M took {} allocations of {target}",
            m_allocs(&c)
        );
    }

    for (j, (k, _)) in borrowed.iter().enumerate() {
        let r = ring(&c, k);
        if j % 2 == 0 {
            assert_eq!(
                r,
                Some(Ring::M),
                "borrowed {j} of {nm} was hit: it survives M's tail walk"
            );
        } else if (j as u64) < nm - 32 {
            assert_eq!(
                r, None,
                "borrowed {j} of {nm} was never hit: M's tail walk evicts it"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Hit-rate guard

/// YCSB's `ZipfianGenerator` over `0..n` with constant `theta`.
struct Zipf {
    n: u64,
    theta: f64,
    alpha: f64,
    zetan: f64,
    eta: f64,
}

impl Zipf {
    fn new(n: u64, theta: f64) -> Zipf {
        let zeta = |n: u64| -> f64 { (1..=n).map(|i| 1.0 / (i as f64).powf(theta)).sum() };
        let zetan = zeta(n);
        let zeta2 = zeta(2);
        Zipf {
            n,
            theta,
            alpha: 1.0 / (1.0 - theta),
            zetan,
            eta: (1.0 - (2.0 / n as f64).powf(1.0 - theta)) / (1.0 - zeta2 / zetan),
        }
    }

    fn next(&self, rng: &mut SimRng) -> u64 {
        let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        let uz = u * self.zetan;
        if uz < 1.0 {
            return 0;
        }
        if uz < 1.0 + 0.5f64.powf(self.theta) {
            return 1;
        }
        let r = (self.n as f64 * (self.eta * u - self.eta + 1.0).powf(self.alpha)) as u64;
        r.min(self.n - 1)
    }
}

/// FNV-1a 64 of `v`'s little-endian bytes: YCSB's scramble.
fn fnv(v: u64) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for b in v.to_le_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// A plain LRU of `cap` entries: whether each access hit.
struct Lru {
    cap: usize,
    tick: u64,
    at: HashMap<u64, u64>,
    order: BTreeMap<u64, u64>,
}

impl Lru {
    fn new(cap: usize) -> Lru {
        Lru {
            cap,
            tick: 0,
            at: HashMap::new(),
            order: BTreeMap::new(),
        }
    }

    fn access(&mut self, k: u64) -> bool {
        self.tick += 1;
        let hit = match self.at.insert(k, self.tick) {
            Some(t) => {
                self.order.remove(&t);
                true
            }
            None => false,
        };
        self.order.insert(self.tick, k);
        if self.at.len() > self.cap {
            let (_, old) = self.order.pop_first().expect("non-empty");
            self.at.remove(&old);
        }
        hit
    }
}

const ZIPF_KEYS: u64 = 1_000_000;
const ZIPF_GETS: u64 = 60_000;
const LRU_CHARGE: u64 = 225;

/// `(misses, distinct keys, LRU misses)` of one seed's stream.
fn hit_rate_run(z: &Zipf, seed: u64) -> (u64, u64, u64) {
    let share = 4 * MIB;
    let c = EntryCache::new(share, 1024).expect("4 MiB cache");
    let mut lru = Lru::new((share / LRU_CHARGE) as usize);
    let mut rng = SimRng::new(seed);
    let mut distinct = HashSet::new();
    let (mut misses, mut lru_misses) = (0u64, 0u64);
    for _ in 0..ZIPF_GETS {
        let i = fnv(z.next(&mut rng)) % ZIPF_KEYS;
        let k = format!("user{i:012}").into_bytes();
        distinct.insert(i);
        let h = key_hash(&k);
        match c.get(h, &k, SEQ) {
            Some(got) => assert_eq!(got, Some(val(i)), "seed {seed}: key {i}"),
            None => {
                misses += 1;
                let f = c.fill(h, &k, Some(&val(i)), SEQ, SEQ);
                assert!(
                    matches!(f, Fill::Live | Fill::Dropped),
                    "seed {seed}: {f:?}"
                );
            }
        }
        if !lru.access(i) {
            lru_misses += 1;
        }
    }
    let st = c.stats();
    assert!(st.allocated_bytes <= st.share_bytes, "seed {seed}: {st:?}");
    (misses, distinct.len() as u64, lru_misses)
}

/// Acceptance 4: on a scrambled zipfian stream the cache misses about once
/// per distinct key, and no more than an LRU of the same bytes.
#[test]
fn hit_rate_guard_misses_track_distinct_keys_and_beat_an_lru() {
    let z = Zipf::new(ZIPF_KEYS, 0.99);
    for seed in seeds("GLUON_EC_POLICY_SEEDS", "GLUON_EC_POLICY_SEED", 2) {
        let rseed = 0x0051_0000 ^ seed;
        let (misses, distinct, lru) =
            match catch_unwind(AssertUnwindSafe(|| hit_rate_run(&z, rseed))) {
                Ok(r) => r,
                Err(p) => panic!(
                    "seed {seed} failed (replay with GLUON_EC_POLICY_SEED={seed}): {}",
                    panic_text(&*p)
                ),
            };
        eprintln!(
            "seed {seed}: {ZIPF_GETS} gets, {distinct} distinct keys, {misses} misses, \
             LRU at {LRU_CHARGE} B per entry {lru} misses"
        );
        assert!(
            misses * 100 <= distinct * 101,
            "seed {seed} (replay with GLUON_EC_POLICY_SEED={seed}): {misses} misses for \
             {distinct} distinct keys: above 1.01 x (the cache does not fill its rings)"
        );
        assert!(
            misses <= lru,
            "seed {seed} (replay with GLUON_EC_POLICY_SEED={seed}): {misses} misses, above \
             the {lru} of an LRU at {LRU_CHARGE} bytes per entry"
        );
    }
}

// ---------------------------------------------------------------------------
// 6. B2: an absent key's first miss fills nothing

/// 10K keys `miss…` whose ghost fingerprints are distinct: no first miss
/// can be a ghost hit on another key's fingerprint, so none may fill. The
/// fingerprint is taken from bits 16-31 of the hash (`entry_cache.rs`);
/// since the slice 051 review one of those bits may tag its origin, so the
/// keys are picked distinct on bits 17-30, which any 15 of the 16 keep.
fn absent_keys(n: usize) -> (Vec<Vec<u8>>, HashSet<u16>) {
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(n);
    let mut i = 0u64;
    while out.len() < n {
        let k = key("miss", i);
        i += 1;
        if seen.insert(fp_core(&k)) {
            out.push(k);
        }
    }
    (out, seen)
}

/// Bits 17-30 of the hash: inside every ghost fingerprint of 15 or 16 of
/// bits 16-31.
fn fp_core(k: &[u8]) -> u16 {
    ((key_hash(k) >> 17) & 0x3FFF) as u16
}

/// Acceptance 6: 10K distinct absent misses link nothing and fill nothing;
/// a second miss of one key fills it, live, in M; value fills are as
/// before.
#[test]
fn an_absent_keys_first_miss_records_only_its_ghost() {
    let c = one_stripe();
    let (keys, fps) = absent_keys(10_000);
    let n = keys.len();
    for (i, k) in keys.iter().enumerate() {
        let h = key_hash(k);
        assert_eq!(c.get(h, k, SEQ), None, "miss {i}");
        // The return value of a first absent miss is not specified.
        let _ = c.fill(h, k, None, SEQ, SEQ);
        assert_eq!(c.peek(h, k), None, "absent miss {i}: nothing is linked");
    }
    let st = c.stats();
    assert_eq!(
        (st.entries, st.fills),
        (0, 0),
        "{n} first absent misses fill nothing (§4.5 amendment): {st:?}"
    );
    assert_eq!(st.ghost_hits, 0, "{st:?}");

    // A second miss of a recent one: a ghost hit, filled straight to M.
    for i in [n - 1, n - 2, n - 3] {
        let k = keys[i].clone();
        let h = key_hash(&k);
        assert_eq!(c.get(h, &k, SEQ), None, "second miss {i}");
        assert_eq!(c.fill(h, &k, None, SEQ, SEQ), Fill::Live, "second miss {i}");
        let v = c.peek(h, &k).expect("the second miss fills");
        assert_eq!(
            (v.ring, v.state, v.value, v.freq),
            (Ring::M, State::Live, None, 0),
            "second miss {i}: an absent entry, live, in M"
        );
        assert_eq!(c.get(h, &k, SEQ), Some(None), "an absent hit");
    }
    let st = c.stats();
    assert_eq!((st.entries, st.fills, st.ghost_hits), (3, 3, 3), "{st:?}");

    // Value fills are unchanged: a first miss fills S. (A key whose
    // fingerprint is none of the absent keys', so not a ghost hit.)
    let k = (0..)
        .map(|i| key("valu", i))
        .find(|k| !fps.contains(&fp_core(k)))
        .expect("a key");
    let h = key_hash(&k);
    assert_eq!(c.fill(h, &k, Some(&val(0)), SEQ, SEQ), Fill::Live);
    let v = c.peek(h, &k).expect("a value fill links its entry");
    assert_eq!((v.ring, v.state, v.freq), (Ring::S, State::Live, 0));
    let st = c.stats();
    assert_eq!((st.entries, st.fills, st.ghost_hits), (4, 4, 3), "{st:?}");
}

// ---------------------------------------------------------------------------
// Review finding (slice 051): an absent miss's fingerprint is no pass to M
// for a value

/// Fills both rings (one stripe, 152-byte entries), then promotes 500 keys
/// `A…` to M: each filled and hit once in S, then pushed out of S by
/// `2 × ns` never-hit fills. Returns the cache, the `A` keys and `ns`.
fn main_with_a(tag: &'static str) -> (EntryCache, Vec<Vec<u8>>, u64) {
    let c = one_stripe();
    let (ns, nm) = per_ring(&c);
    let mut p = Picker::new(&c, tag);
    fill_never_hit(&c, &mut p, ns + nm);
    let a: Vec<Vec<u8>> = (0..500).map(|i| key("A___", i)).collect();
    for (i, k) in a.iter().enumerate() {
        fill(&c, k, i as u64);
        hit(&c, k, i as u64);
    }
    for i in 0..2 * ns {
        let k = key("push", i);
        let f = c.fill(key_hash(&k), &k, Some(&val(i)), SEQ, SEQ);
        assert!(matches!(f, Fill::Live | Fill::Dropped), "{f:?}");
    }
    assert_eq!(a_in_m(&c, &a), 500, "fixture: A promoted to M");
    (c, a, ns)
}

fn a_in_m(c: &EntryCache, a: &[Vec<u8>]) -> usize {
    a.iter().filter(|k| ring(c, k) == Some(Ring::M)).count()
}

/// The slice 051 review's finding, and its ruling: a fingerprint records
/// its origin. One stored by an absent first miss (B2) makes a later
/// absent miss a ghost hit, but a value fill that finds it is no ghost
/// hit: it drops the fingerprint and fills S (probation), counting no
/// ghost hit. The pattern is a check-then-insert: `get(k)` absent (its
/// fingerprint is stored), `put(k)` (its kill finds no entry), `get(k)`
/// (a value miss).
///
/// After both rings fill and 500 keys `A` are promoted to M, `10 × ns`
/// such keys are each missed absent, killed, and filled with a value once.
/// The value fills must go to S like any one-hit value (S3-FIFO keeps
/// one-hit keys out of M), and A must stay in M as in the control, which
/// fills the same number of one-hit values with no absent miss first. A
/// few fills may still meet a colliding fingerprint (15 or 16 bits), so
/// the bound is 1% of the fills, not 0 (the finding: all but 2 of
/// 12,190 went to M, and A fell to 0 of 500).
#[test]
fn a_value_fill_after_an_absent_miss_goes_to_probation() {
    // The control: one-hit value fills only.
    let (c, a, ns) = main_with_a("ctl_");
    let keys = 10 * ns;
    let g0 = c.stats().ghost_hits;
    for i in 0..keys {
        let k = key("one_", i);
        let f = c.fill(key_hash(&k), &k, Some(&val(i)), SEQ, SEQ);
        assert!(matches!(f, Fill::Live | Fill::Dropped), "{f:?}");
    }
    let control_a = a_in_m(&c, &a);
    let control_ghosts = c.stats().ghost_hits - g0;
    eprintln!("control: A in M {control_a}/500, ghost hits {control_ghosts} in {keys} fills");

    // Check-then-insert keys.
    let (c, a, _) = main_with_a("cti_");
    let g0 = c.stats().ghost_hits;
    let (mut to_m, mut in_s) = (0u64, 0u64);
    for i in 0..keys {
        let k = key("cti_", 1 << 30 | i);
        let h = key_hash(&k);
        assert_eq!(c.get(h, &k, SEQ), None, "key {i}");
        let _ = c.fill(h, &k, None, SEQ, SEQ);
        c.kill(h, &k);
        let f = c.fill(h, &k, Some(&val(i)), SEQ, SEQ);
        assert!(matches!(f, Fill::Live | Fill::Dropped), "{f:?}");
        match ring(&c, &k) {
            Some(Ring::M) => to_m += 1,
            Some(Ring::S) => in_s += 1,
            None => {}
        }
    }
    let ghosts = c.stats().ghost_hits - g0;
    let got_a = a_in_m(&c, &a);
    eprintln!(
        "check-then-insert: {to_m} of {keys} value fills went to M ({in_s} to S), \
         ghost hits {ghosts}, A in M {got_a}/500"
    );
    assert!(
        to_m * 100 <= keys,
        "{to_m} of {keys} value fills after an absent miss went straight to M: an absent \
         miss's fingerprint is no ghost hit for a value (slice 051 review)"
    );
    assert!(
        ghosts * 100 <= keys,
        "{ghosts} ghost hits in {keys} value fills after an absent miss: a value fill that \
         finds an absent-tagged fingerprint counts no ghost hit"
    );
    assert!(
        got_a >= control_a,
        "A in M: {got_a} of 500 after the check-then-insert keys, {control_a} in the control: \
         one-hit values displaced main"
    );
}

// ---------------------------------------------------------------------------
// 8. Canaries

#[cfg(gluon_canary)]
mod canaries {
    use super::*;
    use gluon_storage::entry_cache::canary::{Canary, plant};

    fn passes(f: fn()) -> Result<(), String> {
        match catch_unwind(AssertUnwindSafe(f)) {
            Ok(()) => Ok(()),
            Err(e) => Err(panic_text(e.as_ref())),
        }
    }

    #[track_caller]
    fn canary(c: Canary, name: &str, f: fn()) {
        plant(None);
        if let Err(e) = passes(f) {
            panic!("{name}: must pass with nothing planted, failed: {e}");
        }
        plant(Some(c));
        let got = passes(f);
        plant(None);
        match got {
            Ok(()) => panic!("canary {c:?}: the planted bug must fail {name}, but it passed"),
            Err(e) => eprintln!("canary {c:?} caught by {name}: {e}"),
        }
    }

    #[test]
    fn canary_no_borrow_fails_the_cold_cache_test() {
        canary(
            Canary::NoBorrow,
            "a_cold_cache_evicts_nothing_until_both_rings_are_full",
            a_cold_cache_evicts_nothing_until_both_rings_are_full,
        );
    }

    #[test]
    fn canary_no_borrow_fails_the_hit_rate_guard() {
        canary(
            Canary::NoBorrow,
            "hit_rate_guard_misses_track_distinct_keys_and_beat_an_lru",
            hit_rate_guard_misses_track_distinct_keys_and_beat_an_lru,
        );
    }

    #[test]
    fn canary_absent_ghost_passing_a_value_fails_the_review_test() {
        canary(
            Canary::AbsentGhostPassesValue,
            "a_value_fill_after_an_absent_miss_goes_to_probation",
            a_value_fill_after_an_absent_miss_goes_to_probation,
        );
    }

    #[test]
    fn canary_absent_filled_on_first_miss_fails_the_b2_test() {
        canary(
            Canary::FillAbsentOnFirstMiss,
            "an_absent_keys_first_miss_records_only_its_ghost",
            an_absent_keys_first_miss_records_only_its_ghost,
        );
    }
}
