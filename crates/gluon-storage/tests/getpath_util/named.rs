//! Slice 047: tests named by the canaries (`tests/getpath_canary.rs`) and
//! run by the acceptance files. Each panics on failure.
//!
//! | Canary | Named tests |
//! |---|---|
//! | `StitchDropsLastByte16` | [`db_matches_the_model`] |
//! | `CacheInsertSkipsExisting` | [`a_key_inserted_twice_is_charged_once`]; [`concurrent_cold_gets_keep_the_charge_exact`] |
//! | `VerifiedRecordedAtK1` | [`forged_pages_fail_every_time`] |
//! | `VerifiedTrustsTrailer` | [`a_flip_after_a_good_read_is_corruption`] |
//!
//! The gate's canaries name tests of `getpath_util/gate.rs`.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use gluon_storage::cache::{BlockCache, ENTRY_OVERHEAD};
use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::{Kind, Seq};
use gluon_storage::{Db, Error, Options, Snapshot, WriteBatch};

use super::*;
use crate::g4_util::{self, PAGE_COST, Region, Rng, Store, all_inline};
use crate::getcpu_util::key_hdr;

// ===========================================================================
// The engine against a model

/// A key's versions, oldest first: `(seq, value)`, `None` a tombstone.
pub type History = Vec<(Seq, Option<Vec<u8>>)>;

/// The versions of each key: `(seq, value or None for a deletion)`, oldest
/// first.
#[derive(Debug, Default, Clone)]
pub struct Versions(pub BTreeMap<Vec<u8>, History>);

impl Versions {
    pub fn at(&self, k: &[u8], snap: Seq) -> Option<Vec<u8>> {
        self.0
            .get(k)?
            .iter()
            .rev()
            .find(|(s, _)| *s <= snap)
            .and_then(|(_, v)| v.clone())
    }

    pub fn latest(&self) -> BTreeMap<Vec<u8>, Vec<u8>> {
        self.0
            .iter()
            .filter_map(|(k, vs)| {
                vs.last()
                    .and_then(|(_, v)| v.clone())
                    .map(|v| (k.clone(), v))
            })
            .collect()
    }
}

/// Keys of the engine differential: lengths 0..=24 and 1,024 under
/// prefixes of 0 to 16 bytes, head ties (the tie family), `FF` keys.
fn db_keys(rng: &mut SimRng) -> Vec<Vec<u8>> {
    let mut keys = vec![Vec::new()];
    for f in 0..=16usize {
        let prefix = vec![b'A' + f as u8; f];
        for d in (0..=255u32).step_by(4) {
            let room = 24 - f - 1;
            let tl = rng.below(room as u64 + 1) as usize;
            let mut k = prefix.clone();
            k.push(d as u8);
            for x in 0..tl {
                k.push(if x % 5 == 4 {
                    0xFF
                } else {
                    b'a' + ((x as u64 * 3 + d as u64) % 26) as u8
                });
            }
            keys.push(k);
        }
    }
    for i in 0..300 {
        keys.push(tie_key(i / 10, i));
    }
    for i in 0..20u8 {
        let mut k = vec![0xFF; 1_024];
        k[1_022] = i;
        keys.push(k);
    }
    keys.push(vec![0xFF; 16]);
    keys.sort();
    keys.dedup();
    keys
}

/// A value for the engine differential: mostly inline, some run values,
/// rarely a large one.
fn db_value(rng: &mut SimRng, k: &[u8], s: u64) -> Vec<u8> {
    let len = match rng.below(100) {
        0 => 70_000,
        1..=12 => 600 + rng.below(1_500) as usize,
        13..=15 => 0,
        _ => rng.below(300) as usize,
    };
    value(k, s, len)
}

/// Absent keys around `keys`: each with `00` appended, each with its last
/// byte dropped (when not a key), and keys past every key.
fn absent_keys(keys: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let set: std::collections::BTreeSet<&Vec<u8>> = keys.iter().collect();
    let mut out = Vec::new();
    for k in keys.iter().step_by(3) {
        let mut a = k.clone();
        a.push(0);
        if !set.contains(&a) {
            out.push(a);
        }
        if !k.is_empty() {
            let b = k[..k.len() - 1].to_vec();
            if !set.contains(&b) {
                out.push(b);
            }
        }
    }
    out.push(vec![0xFF; 1_025]);
    out.push(vec![0xFF; 17]);
    out
}

/// Every read of `db` against `m` at the latest seq and at each of
/// `snaps`: `get` of every key and the absent keys, `get_at` of every
/// key at every snapshot, `multi_get` in batches, and scans.
/// `get_at` of `k` at `snap` (seq `seq`) against the model.
fn check_at(db: &Db, m: &Versions, snap: &Snapshot, seq: Seq, k: &[u8], ctx: &str) {
    let got = db
        .get_at(snap, k)
        .unwrap_or_else(|e| panic!("{ctx}: get_at {seq} {}: {e}", show(k)));
    let want = m.at(k, seq);
    assert!(
        got == want,
        "{ctx}: get_at seq {seq} {}: got {:?} B, want {:?} B",
        show(k),
        got.map(|v| v.len()),
        want.map(|v| v.len())
    );
}

fn check_db(db: &Db, m: &Versions, snaps: &[(Snapshot, Seq)], absent: &[Vec<u8>], ctx: &str) {
    let latest = m.latest();
    // First the keys with several versions at every snapshot, oldest
    // first (ruling Q3): the first read of their key pages is a snapshot
    // read, which the full check serves (later reads of the same bytes
    // take V's identity path, or the cache).
    for (snap, seq) in snaps {
        for (k, vs) in m.0.iter() {
            if vs.len() >= 2 {
                check_at(db, m, snap, *seq, k, ctx);
            }
        }
    }
    for k in m.0.keys() {
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
        assert!(
            got.as_ref() == latest.get(k),
            "{ctx}: get {} ({} B): got {:?} B, want {:?} B",
            show(k),
            k.len(),
            got.as_ref().map(Vec::len),
            latest.get(k).map(Vec::len)
        );
    }
    for k in absent {
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx}: get absent {}: {e}", show(k)));
        assert!(
            got.as_ref() == latest.get(k),
            "{ctx}: get absent {}: got {:?} B",
            show(k),
            got.map(|v| v.len())
        );
    }
    for (snap, seq) in snaps {
        // Every fifth key with one version.
        for (j, (k, vs)) in m.0.iter().enumerate() {
            if vs.len() < 2 && j % 5 == 0 {
                check_at(db, m, snap, *seq, k, ctx);
            }
        }
    }
    let keys: Vec<Vec<u8>> = m.0.keys().cloned().chain(absent.iter().cloned()).collect();
    for chunk in keys.chunks(61) {
        let refs: Vec<&[u8]> = chunk.iter().map(Vec::as_slice).collect();
        let got = db
            .multi_get(&refs)
            .unwrap_or_else(|e| panic!("{ctx}: multi_get: {e}"));
        for (k, g) in chunk.iter().zip(got) {
            assert!(
                g.as_ref() == latest.get(k),
                "{ctx}: multi_get {}: a wrong answer",
                show(k)
            );
        }
    }
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    let want: Vec<(Vec<u8>, Vec<u8>)> = latest.into_iter().collect();
    assert!(
        got == want,
        "{ctx}: the full scan: {} pairs, want {}",
        got.len(),
        want.len()
    );
}

/// The options of the engine differential: memtables of 64 KiB, up to 4
/// sealed ones, `Manual` background, a cache of `cache` bytes.
fn diff_opts(cache: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 10;
    o.max_imms = 4;
    o.l0_compaction_trigger = 4;
    o.l0_stop_trigger = 64;
    o.background = Background::Manual;
    o.block_cache_bytes = cache;
    o
}

/// The cache sizes acceptance 1 names: off, 8 pages, on (8 MiB).
pub const CACHES: [(&str, u64); 3] = [
    ("cache off", 0),
    ("cache of 8 pages", 8 * PAGE_COST),
    ("cache on", 8 << 20),
];

/// **Acceptance 1 (engine).** For each cache size of [`CACHES`]: a store
/// written from seed `seed` (keys of [`db_keys`], several versions of some,
/// tombstones, inline, run and large values) is read against a model with
/// an empty memtable (everything flushed), a full one (writes not
/// flushed), and sealed ones (`Manual`: sealed, not yet flushed), at the
/// latest seq and at snapshots taken between writes (every seq of the hot
/// keys' versions); absent keys between, before and after; `multi_get`
/// and a full scan.
pub fn db_matches_the_model(seed: u64) {
    for (cname, cache) in CACHES {
        let ctx = format!("seed {seed}, {cname}");
        let mut rng = SimRng::new(seed ^ 0x0047_D1FF);
        let keys = db_keys(&mut rng);
        let absent = absent_keys(&keys);
        let fs = SimFs::new();
        let db = Db::open(Arc::new(fs), g3c_util::dir(), diff_opts(cache))
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        let mut m = Versions::default();
        let mut snaps: Vec<(Snapshot, Seq)> = Vec::new();
        let put = |db: &Db, m: &mut Versions, k: &[u8], v: Option<Vec<u8>>| {
            let s = match &v {
                Some(v) => db.put(k, v),
                None => db.delete(k),
            }
            .unwrap_or_else(|e| panic!("{ctx}: write {}: {e}", show(k)));
            m.0.entry(k.to_vec()).or_default().push((s, v));
            while db.shape().imms >= 3 {
                db.run_background_once().unwrap();
            }
        };
        // Load, with three hot keys in 12 versions each and a snapshot
        // after each version.
        for (i, k) in keys.iter().enumerate() {
            let v = db_value(&mut rng, k, i as u64);
            put(&db, &mut m, k, Some(v));
        }
        let hot = [
            keys[3].clone(),
            keys[keys.len() / 2].clone(),
            tie_key(7, 75),
        ];
        for ver in 0..12u64 {
            for h in &hot {
                let v = if ver % 5 == 4 {
                    None
                } else {
                    Some(db_value(&mut rng, h, 100 + ver))
                };
                put(&db, &mut m, h, v);
            }
            let s = db.snapshot();
            let q = s.seq();
            snaps.push((s, q));
        }
        for (i, k) in keys.iter().enumerate() {
            if i % 11 == 2 {
                put(&db, &mut m, k, None);
            }
        }
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        while db.run_background_once().unwrap() {}
        assert_eq!(db.shape().imms, 0, "{ctx}: test bug: sealed memtables left");
        check_db(&db, &m, &snaps, &absent, &format!("{ctx}, empty memtable"));
        // A full memtable: updates not flushed.
        for (i, k) in keys.iter().enumerate() {
            if i % 7 == 1 {
                let v = db_value(&mut rng, k, 1_000 + i as u64);
                put(&db, &mut m, k, Some(v));
            }
        }
        let s = db.snapshot();
        let q = s.seq();
        snaps.push((s, q));
        check_db(&db, &m, &snaps, &absent, &format!("{ctx}, full memtable"));
        // Sealed memtables: enough writes to seal, none flushed.
        let mut i = 0usize;
        while db.shape().imms == 0 {
            let k = &keys[(i * 13) % keys.len()];
            let v = value(k, 5_000 + i as u64, 200 + (i % 300));
            let s = db.put(k, &v).unwrap();
            m.0.entry(k.clone()).or_default().push((s, Some(v)));
            i += 1;
            assert!(i < 100_000, "{ctx}: test bug: nothing sealed");
        }
        check_db(
            &db,
            &m,
            &snaps,
            &absent,
            &format!("{ctx}, sealed memtables"),
        );
        while db.run_background_once().unwrap() {}
        check_db(&db, &m, &snaps, &absent, &format!("{ctx}, drained"));
        drop(snaps);
        db.close().unwrap();
    }
}

// ===========================================================================
// M: the memtable race

/// A writer's key `i`: unique, so each put is one new key.
pub fn race_key(i: u64) -> Vec<u8> {
    format!("race{i:08}").into_bytes()
}

pub fn race_value(i: u64) -> Vec<u8> {
    value(&race_key(i), i, 24 + (i % 40) as usize)
}

/// **M, acceptance 5.** One writer puts `puts` new keys, with a memtable
/// switch (`flush`, `Inline`) every 100 puts, so every 100th put lands in
/// an empty memtable; after each put it reads its key back (a get started
/// after the put's acknowledgement). Eight readers run meanwhile:
///
/// - each `get` of a key acknowledged before it started sees it;
/// - each snapshot sees exactly the keys whose seqs it covers: with seq
///   `s`, the key put at `s` (the newest it covers, perhaps not yet
///   acknowledged) is visible at it and the next key is not.
///
/// The writer's puts take consecutive seqs (checked), so a seq names its
/// key. Seed `seed` drives the readers' choices.
pub fn memtable_race(seed: u64, puts: u64) {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.background = Background::Inline;
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 64;
    o.block_cache_bytes = 64 * PAGE_COST;
    let db = Arc::new(
        Db::open(Arc::new(SimFs::new()), g3c_util::dir(), o)
            .unwrap_or_else(|e| panic!("seed {seed}: open: {e}")),
    );
    // A first key, so the base seq is known before the readers start.
    let base = db.put(b"race-base", b"x").unwrap() + 1;
    let acked = Arc::new(AtomicU64::new(0));
    let done = Arc::new(AtomicBool::new(false));
    let checks = Arc::new(AtomicU64::new(0));
    let planted = Planted::here();
    std::thread::scope(|sc| {
        let mut readers = Vec::new();
        for r in 0..8u64 {
            let (db, acked, done, checks) = (&db, &acked, &done, &checks);
            readers.push(sc.spawn(move || {
                planted.plant();
                let mut rng = SimRng::new(seed.wrapping_mul(31) ^ r);
                while !done.load(Ordering::Acquire) {
                    let a = acked.load(Ordering::Acquire);
                    if a > 0 {
                        // The newest acknowledged key, and an older one.
                        for i in [a - 1, rng.below(a)] {
                            let got = db
                                .get(&race_key(i))
                                .unwrap_or_else(|e| panic!("seed {seed}: reader {r}: {e}"));
                            assert!(
                                got == Some(race_value(i)),
                                "seed {seed}: reader {r}: get of key {i}, acknowledged before \
                                 the get started ({a} acknowledged), returned {:?} B",
                                got.map(|v| v.len())
                            );
                        }
                    }
                    let snap = db.snapshot();
                    let s = snap.seq();
                    if s >= base {
                        let i = s - base;
                        if i < puts {
                            let got = db.get_at(&snap, &race_key(i)).unwrap();
                            assert!(
                                got == Some(race_value(i)),
                                "seed {seed}: reader {r}: snapshot at seq {s} does not see key \
                                 {i}, put at that seq (key {} after a memtable switch)",
                                if i.is_multiple_of(100) {
                                    "first"
                                } else {
                                    "not first"
                                }
                            );
                            let next = db.get_at(&snap, &race_key(i + 1)).unwrap();
                            assert!(
                                next.is_none(),
                                "seed {seed}: reader {r}: snapshot at seq {s} sees key {}",
                                i + 1
                            );
                        }
                    }
                    checks.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }
        let writer = || {
            // Start once every reader is running.
            while checks.load(Ordering::Relaxed) < 8 {
                std::thread::yield_now();
            }
            for i in 0..puts {
                if i % 100 == 0 && i > 0 {
                    db.flush()
                        .unwrap_or_else(|e| panic!("seed {seed}: flush: {e}"));
                }
                let s = db
                    .put(&race_key(i), &race_value(i))
                    .unwrap_or_else(|e| panic!("seed {seed}: put {i}: {e}"));
                assert_eq!(
                    s,
                    base + i,
                    "seed {seed}: test bug: the writer's seqs are not consecutive"
                );
                acked.store(i + 1, Ordering::Release);
                let got = db.get(&race_key(i)).unwrap();
                assert!(
                    got == Some(race_value(i)),
                    "seed {seed}: the writer's get of key {i}, just acknowledged ({}), returned \
                     {:?} B",
                    if i.is_multiple_of(100) {
                        "the first put into an empty memtable"
                    } else {
                        "not the first in its memtable"
                    },
                    got.map(|v| v.len())
                );
            }
        };
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(writer));
        done.store(true, Ordering::Release);
        for h in readers {
            if let Err(p) = h.join() {
                std::panic::resume_unwind(p);
            }
        }
        if let Err(p) = r {
            std::panic::resume_unwind(p);
        }
    });
    assert!(
        checks.load(Ordering::Relaxed) > 0,
        "seed {seed}: test bug: no reader check ran"
    );
}

// ===========================================================================
// C: the cache's existing-key check

/// **C.** `BlockCache::insert` of a key it holds keeps one entry charged
/// once (on one shard and on several), through a stream of other inserts
/// that evicts: the charge stays the held entries' charge.
pub fn a_key_inserted_twice_is_charged_once() {
    const LEN: u64 = 100;
    let charge = LEN + ENTRY_OVERHEAD;
    for shards in [1usize, 4] {
        let cap = 16 * charge;
        let c: BlockCache<Vec<u8>> = BlockCache::with_shards(cap, shards);
        c.insert(1, 7, Arc::new(vec![1; LEN as usize]), LEN);
        c.insert(1, 7, Arc::new(vec![2; LEN as usize]), LEN);
        assert_eq!(
            (c.entries(), c.usage()),
            (1, charge),
            "{shards} shards: a key inserted twice: entries and charge"
        );
        for i in 0..200u64 {
            c.insert(2, i, Arc::new(vec![3; LEN as usize]), LEN);
            c.insert(2, i, Arc::new(vec![4; LEN as usize]), LEN);
            assert_eq!(
                c.usage(),
                c.entries() * charge,
                "{shards} shards: after insert {i} (twice): the charge is not the entries'"
            );
            assert!(c.usage() <= cap, "{shards} shards: past the capacity");
        }
    }
}

/// **C (engine).** Eight threads `get` keys of 24 key pages of an
/// inline store through a cache of 8 pages, in lockstep rounds: in even
/// rounds all eight `get` the same key at once (so they miss, read and
/// admit the same page together), in odd rounds each its own. After each
/// round, with every thread waiting at a barrier (the cache quiescent),
/// the charge is exactly the resident pages' (`g4_util::assert_charge`):
/// a duplicate admitted by a racing miss is caught before eviction heals
/// it (ruling Q4). Every answer is right. Failures are recorded and
/// reported after the threads finish, so none waits on a barrier forever.
pub fn concurrent_cold_gets_keep_the_charge_exact() {
    const ROUNDS: u64 = 600;
    let s = Store::build("getpath concurrent", &[Region::new("c", 3_000, all_inline)]);
    let cache = 8 * PAGE_COST;
    let (db, _log) = s.open(g4_util::read_opts(cache), "getpath concurrent");
    let groups: Vec<u32> = (0..s.geo.groups()).step_by(3).take(24).collect();
    let keys: Vec<Vec<u8>> = groups.iter().map(|&o| s.keys_of(o)[0].clone()).collect();
    let planted = Planted::here();
    let barrier = std::sync::Barrier::new(8);
    let failure: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let fail = |m: String| {
        let mut f = failure.lock().unwrap_or_else(|e| e.into_inner());
        if f.is_none() {
            *f = Some(m);
        }
    };
    std::thread::scope(|sc| {
        for t in 0..8u64 {
            let (db, keys, model, barrier, fail) = (&db, &keys, &s.model, &barrier, &fail);
            sc.spawn(move || {
                planted.plant();
                // The same sequence on every thread: the shared keys.
                let mut common = Rng::new(0x0047_C0FF);
                let mut own = Rng::new(0x0047_C000 + t);
                for round in 0..ROUNDS {
                    let n = keys.len() as u64;
                    let c = common.below(n);
                    let i = if round % 2 == 0 { c } else { own.below(n) };
                    let k = &keys[i as usize];
                    barrier.wait();
                    match db.get(k) {
                        Ok(got) if got.as_ref() == model.get(k) => {}
                        Ok(_) => fail(format!("thread {t}, round {round}: a wrong answer")),
                        Err(e) => fail(format!("thread {t}, round {round}: {e}")),
                    }
                    if barrier.wait().is_leader() {
                        let ctx = format!("after round {round} of 8 threads' cold gets");
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            g4_util::assert_charge(db, cache, &ctx);
                        }));
                        if let Err(p) = r {
                            fail(panic_text(p.as_ref()));
                        }
                    }
                    barrier.wait();
                }
            });
        }
    });
    if let Some(f) = failure.into_inner().unwrap_or_else(|e| e.into_inner()) {
        panic!("{f}");
    }
    g4_util::assert_charge(&db, cache, "after 8 threads of cold gets");
    db.close().unwrap();
}

// ===========================================================================
// V: verified once per page's bytes

/// The options of the V tests: the cache off, so every `get` reads its
/// key page.
pub fn cache_off() -> Options {
    g4_util::read_opts(0)
}

/// A live key of group `o` of `s`.
pub fn key_in(s: &PathStore, o: u32) -> Vec<u8> {
    s.live_keys_of(o)
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("{}: test bug: group {o} has no live key", s.name))
}

/// A `get` that must be `Corruption`.
#[track_caller]
pub fn expect_corruption(db: &Db, k: &[u8], ctx: &str) {
    match db.get(k) {
        Err(Error::Corruption(_)) => {}
        other => panic!(
            "{ctx}: get {}: want Corruption, got {:?}",
            show(k),
            other.map(|v| v.map(|v| v.len()))
        ),
    }
}

/// A `get` that must return the model's value.
#[track_caller]
pub fn expect_value(s: &PathStore, db: &Db, k: &[u8], ctx: &str) {
    let got = db
        .get(k)
        .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
    assert!(
        got.as_ref() == s.model.get(k),
        "{ctx}: get {}: got {:?} B, want {:?} B",
        show(k),
        got.as_ref().map(Vec::len),
        s.model.get(k).map(Vec::len)
    );
}

/// The inline store of the V and corruption tests.
pub fn v_store() -> PathStore {
    PathStore::build("getpath inline", &inline_spec(1_500), 0x0047_5107)
}

/// **V canary `VerifiedRecordedAtK1`.** Each checksum-valid forgery
/// ([`FORGES`]) and a resealed tag flip, in place before the store reads
/// the page, with the cache off: three `get`s of a key on it are each
/// `Corruption` (the first read must not record the page as verified at
/// K1), a good key on another page reads right, and the bad page still
/// fails.
pub fn forged_pages_fail_every_time() {
    let s = v_store();
    for (n, f) in FORGES.into_iter().enumerate() {
        let (o, bad) = forge_somewhere(&s, 3 + 7 * n as u32, f);
        let p = s.key_page(o);
        let ctx = format!("{}: {f:?} on key page {p} (group {o}), read cold", s.name);
        let (db, swap) = s.open(cache_off(), &ctx);
        swap.set_page(&s.path, p, &bad);
        let k = key_in(&s, o);
        for pass in 0..3 {
            expect_corruption(&db, &k, &format!("{ctx}, pass {pass}"));
        }
        let o2 = (o + s.geo.groups() / 2) % (s.geo.groups() - 1);
        expect_value(&s, &db, &key_in(&s, o2), &format!("{ctx}, a good page"));
        expect_corruption(&db, &k, &format!("{ctx}, again"));
        db.close().unwrap();
    }
}

/// **V canary `VerifiedTrustsTrailer`.** After a good read of a key page
/// (cache off), one bit of it flips on disk, unresealed, in the value
/// heap, the key heap, a tag, the header and the checksum: each `get` of
/// a key on it is `Corruption` (K1 runs on every read), twice; with the
/// bytes restored, the key reads right again.
pub fn a_flip_after_a_good_read_is_corruption() {
    let s = v_store();
    let o = s.geo.groups() / 3;
    let p = s.key_page(o);
    let page = s.page(p);
    let h = key_hdr(&page);
    let flips = [
        ("value heap", h.vheap_off + h.vheap_len / 2),
        ("key heap", h.kheap_off + h.kheap_len / 2),
        ("a tag", crate::getcpu_util::tag_at(h.n / 2)),
        ("header (n)", 0x04),
        ("trailer (checksum)", 0xFFA),
    ];
    let k = key_in(&s, o);
    for (region, at) in flips {
        let ctx = format!(
            "{}: key page {p}, {region} (byte {at}) flipped after a good read",
            s.name
        );
        let (db, swap) = s.open(cache_off(), &ctx);
        expect_value(&s, &db, &k, &format!("{ctx}: the good read"));
        expect_value(&s, &db, &k, &format!("{ctx}: a second good read"));
        let mut bad = page;
        bad[at] ^= 0x10;
        swap.set_page(&s.path, p, &bad);
        for pass in 0..2 {
            expect_corruption(&db, &k, &format!("{ctx}, pass {pass}"));
        }
        swap.restore_page(&s.path, p);
        expect_value(&s, &db, &k, &format!("{ctx}: restored"));
        db.close().unwrap();
    }
}

/// **Separators (a guard of `check_against_level0`).** The separator
/// forgeries ([`Forge::LastKey`], [`Forge::LastSeq`]: valid pages whose
/// last entry is not level 0's separator, in key or in seq alone), read
/// through `Db::get` with the cache off and on: `Corruption` for every
/// live key of the page, twice, and nothing admitted.
pub fn forged_separators_are_corruption() {
    let s = v_store();
    for f in [Forge::LastKey, Forge::LastSeq] {
        let (o, bad) = forge_somewhere(&s, 11, f);
        let p = s.key_page(o);
        for (cname, cache) in [("cache off", 0), ("cache on", 8u64 << 20)] {
            let ctx = format!("{}: {f:?} on key page {p} (group {o}), {cname}", s.name);
            let (db, swap) = s.open(g4_util::read_opts(cache), &ctx);
            swap.set_page(&s.path, p, &bad);
            for k in s.live_keys_of(o) {
                for pass in 0..2 {
                    expect_corruption(&db, &k, &format!("{ctx}, pass {pass}"));
                }
            }
            assert_eq!(db.cache_entries(), 0, "{ctx}: the bad page was admitted");
            db.close().unwrap();
        }
    }
}

/// Keeps `Kind` and `WriteBatch` in use for the files that include this
/// module but not every test.
pub fn _unused(_: Kind, _: WriteBatch) {}
