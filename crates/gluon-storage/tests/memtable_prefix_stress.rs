//! Slice 016, acceptance 2 (`the design notes`):
//! a concurrent stress test of insert, get and range under the new
//! structure (inline prefix, guard-scoped reads).
//!
//! One writer inserts a seeded history (seq 1..=N, in order, as the
//! engine's writer mutex does). Reader threads loop until the writer ends,
//! then make one more pass:
//!
//! - **get**: read `cap = max_seq()`, then `get(key, snap)` for a `snap <=
//!   cap` must return exactly the model's newest version at or below `snap`
//!   (requirement 5: snapshot visibility and the `max_seq` publish order).
//! - **range**: read `cap`, then stream `range(start)`. The raw stream is
//!   strictly increasing in `cmp_internal` order, every item is the
//!   history's entry for its seq (no torn or mixed entries), and the items
//!   with `seq <= cap` are exactly the model's, at least up to the
//!   reader's limit.
//!
//! Keys stress the prefix: the empty key, `00` and `FF` runs around 8
//! bytes, short keys and the same keys with real `0x00` bytes appended,
//! keys sharing their first 8 bytes, `gluon-bench`-shaped keys, and
//! 1,024-byte keys differing only in the last byte. Probes also use keys
//! that are never written.
//!
//! The thread interleaving varies from run to run; what is checked does
//! not depend on it. A failure names its seed.
//!
//! Knobs: `GLUON_MEMTABLE_SEEDS=n` (default 4) and `GLUON_MEMTABLE_SEED=n`
//! (replay one); `GLUON_MEMTABLE_STRESS_OPS` (default 50,000 inserts per
//! seed); `GLUON_MEMTABLE_STRESS_READERS` (default 4).

use std::collections::BTreeSet;
use std::env;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::thread;

use gluon_storage::fs::SimRng;
use gluon_storage::key::{Kind, MAX_SEQ, Seq, cmp_internal};
use gluon_storage::memtable::{MemIter, MemRange, Memtable};

type Item = (Vec<u8>, Seq, Kind, Vec<u8>);

fn env_u64(name: &str, default: u64) -> u64 {
    env::var(name)
        .map(|s| {
            s.trim()
                .parse()
                .unwrap_or_else(|_| panic!("{name} must be a u64"))
        })
        .unwrap_or(default)
}

fn seeds(default: u64) -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_MEMTABLE_SEED") {
        return vec![s.trim().parse().expect("GLUON_MEMTABLE_SEED must be a u64")];
    }
    (0..env_u64("GLUON_MEMTABLE_SEEDS", default)).collect()
}

fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{:02x?}..({} bytes)", &k[..12], k.len())
    } else {
        format!("{k:02x?}")
    }
}

fn mix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^ (x >> 33)
}

/// The written keys (sorted) and extra probe keys that are never written.
fn key_sets() -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let mut written: BTreeSet<Vec<u8>> = BTreeSet::new();
    written.insert(Vec::new());
    for n in [1, 2, 7, 8, 9, 16] {
        written.insert(vec![0x00; n]);
        written.insert(vec![0xFF; n]);
    }
    for k in [
        &b"ab"[..],
        b"ab\0\0",
        b"abcdefg\0",
        b"abcdefgh",
        b"abcdefgh\0",
    ] {
        written.insert(k.to_vec());
    }
    for d in [0x00, 0x7F, 0x80, 0xFF] {
        let mut k = b"samehead".to_vec();
        k.extend(std::iter::repeat_n(b'x', 23));
        k.push(d);
        written.insert(k);
        let mut k = vec![b'L'; 1023];
        k.push(d);
        written.insert(k);
    }
    for i in 0..24u64 {
        let mut k = (2 * i).to_be_bytes().to_vec();
        k.extend([0u8; 8]);
        written.insert(k);
    }

    // Probes next to written keys: padding against real zeros, one byte
    // more or less, and between bench-shaped keys.
    let mut probes: BTreeSet<Vec<u8>> = BTreeSet::new();
    for k in &written {
        let mut z = k.clone();
        z.push(0x00);
        probes.insert(z);
        if let Some((_, init)) = k.split_last() {
            probes.insert(init.to_vec());
        }
    }
    probes.insert(b"a".to_vec());
    probes.insert(b"ab\0".to_vec());
    probes.insert(vec![0xFF; 1024]);
    for i in 0..24u64 {
        let mut k = (2 * i + 1).to_be_bytes().to_vec();
        k.extend([0u8; 8]);
        probes.insert(k);
    }
    let probes = probes.difference(&written).cloned().collect();
    (written.into_iter().collect(), probes)
}

/// The op inserted at `seq`: key index, kind and a value whose bytes all
/// depend on `seq`.
fn op(seed: u64, seq: Seq, n_keys: usize) -> (usize, Kind, Vec<u8>) {
    let h = mix(seed ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let idx = (h % n_keys as u64) as usize;
    if h >> 60 < 3 {
        return (idx, Kind::Tombstone, Vec::new());
    }
    let len = 8 + ((h >> 8) % 64) as usize;
    let mut v = seq.to_le_bytes().to_vec();
    v.extend((8..len).map(|j| (mix(seq ^ ((j as u64) << 40)) >> 7) as u8));
    (idx, Kind::Value, v)
}

/// The whole history in internal order, as `(key index, seq)`. Keys are
/// sorted, so key index order is key order.
fn history_sorted(seed: u64, n_keys: usize, ops: Seq) -> Vec<(usize, Seq)> {
    let mut all: Vec<(usize, Seq)> = (1..=ops).map(|s| (op(seed, s, n_keys).0, s)).collect();
    all.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    all
}

struct Shared<'a> {
    seed: u64,
    keys: &'a [Vec<u8>],
    probes: &'a [Vec<u8>],
    sorted: &'a [(usize, Seq)],
    m: &'a Arc<Memtable>,
}

impl Shared<'_> {
    fn ctx(&self) -> String {
        let seed = self.seed;
        format!("seed {seed} (replay with GLUON_MEMTABLE_SEED={seed})")
    }

    /// The model's `get(key, snapshot)`.
    fn model_get(&self, key: &[u8], snapshot: Seq) -> Option<(Seq, Kind, Vec<u8>)> {
        let idx = self.keys.binary_search_by(|k| k.as_slice().cmp(key)).ok()?;
        let lo = self.sorted.partition_point(|e| e.0 < idx);
        self.sorted[lo..]
            .iter()
            .take_while(|e| e.0 == idx)
            .find(|e| e.1 <= snapshot)
            .map(|&(_, s)| {
                let (_, kind, v) = op(self.seed, s, self.keys.len());
                (s, kind, v)
            })
    }

    /// The model's entries with user key `>= start` and `seq <= cap`, at
    /// most `limit`.
    fn model_range(&self, start: &[u8], cap: Seq, limit: usize) -> Vec<(Vec<u8>, Seq)> {
        let first = self.keys.partition_point(|k| k.as_slice() < start);
        let lo = self.sorted.partition_point(|e| e.0 < first);
        self.sorted[lo..]
            .iter()
            .filter(|e| e.1 <= cap)
            .take(limit)
            .map(|&(i, s)| (self.keys[i].clone(), s))
            .collect()
    }

    fn pick_key(&self, rng: &mut SimRng) -> Vec<u8> {
        if rng.chance(1, 4) {
            self.probes[rng.below(self.probes.len() as u64) as usize].clone()
        } else {
            self.keys[rng.below(self.keys.len() as u64) as usize].clone()
        }
    }

    fn check_get(&self, rng: &mut SimRng) {
        let key = self.pick_key(rng);
        let cap = self.m.max_seq();
        let snap = match rng.below(4) {
            0 => rng.below(cap + 1),
            1 => cap.saturating_sub(rng.below(16)),
            _ => cap,
        };
        let got = self.m.get(&key, snap);
        let want = self.model_get(&key, snap);
        assert!(
            got == want,
            "{}: get({}, {snap}) with max_seq {cap}: got {:?}, want {:?}",
            self.ctx(),
            show(&key),
            got.as_ref().map(|g| (g.0, g.1)),
            want.as_ref().map(|w| (w.0, w.1))
        );
    }

    fn check_range(&self, rng: &mut SimRng) {
        let start = if rng.chance(1, 8) {
            Vec::new()
        } else {
            self.pick_key(rng)
        };
        let limit = match rng.below(5) {
            0 | 1 => 1 + rng.below(8) as usize,
            2 | 3 => 1 + rng.below(200) as usize,
            _ => usize::MAX,
        };
        let cap = self.m.max_seq();
        let mut visible: Vec<(Vec<u8>, Seq)> = Vec::new();
        let mut prev: Option<(Vec<u8>, Seq)> = None;
        for (k, s, kind, v) in self.m.range(&start) {
            let ctx = || format!("{}: range({}) at max_seq {cap}", self.ctx(), show(&start));
            assert!(
                k.as_slice() >= start.as_slice(),
                "{}: yielded {} before the start",
                ctx(),
                show(&k)
            );
            if let Some((pk, ps)) = &prev {
                assert!(
                    cmp_internal(pk, *ps, &k, s).is_lt(),
                    "{}: not strictly increasing: ({}, {ps}) then ({}, {s})",
                    ctx(),
                    show(pk),
                    show(&k)
                );
            }
            let (idx, wkind, wv) = op(self.seed, s, self.keys.len());
            assert!(
                (1..=MAX_SEQ).contains(&s) && self.keys[idx] == k && wkind == kind && wv == v,
                "{}: ({}, {s}) is not the entry written at seq {s}",
                ctx(),
                show(&k)
            );
            if s <= cap {
                visible.push((k.clone(), s));
                if visible.len() == limit {
                    break;
                }
            }
            prev = Some((k, s));
        }
        let want = self.model_range(&start, cap, limit);
        if visible != want {
            let at = visible
                .iter()
                .zip(&want)
                .position(|(g, w)| g != w)
                .unwrap_or(visible.len().min(want.len()));
            panic!(
                "{}: range({}) at max_seq {cap}, limit {limit}: {} visible items, want {}; first difference at {at}: got {:?}, want {:?}",
                self.ctx(),
                show(&start),
                visible.len(),
                want.len(),
                visible.get(at).map(|e| (show(&e.0), e.1)),
                want.get(at).map(|e| (show(&e.0), e.1))
            );
        }
    }
}

fn run_seed(seed: u64, ops: Seq, readers: usize) {
    let (keys, probes) = key_sets();
    let sorted = history_sorted(seed, keys.len(), ops);
    let m = Arc::new(Memtable::new());
    let sh = Shared {
        seed,
        keys: &keys,
        probes: &probes,
        sorted: &sorted,
        m: &m,
    };
    let done = AtomicBool::new(false);
    let ready = AtomicUsize::new(0);
    let mid_write_reads = AtomicU64::new(0);

    thread::scope(|s| {
        for id in 0..readers {
            let (sh, done, mid, ready) = (&sh, &done, &mid_write_reads, &ready);
            s.spawn(move || {
                ready.fetch_add(1, AtomicOrdering::AcqRel);
                let mut rng = SimRng::new(mix(seed ^ ((id as u64 + 1) << 48)));
                loop {
                    let finished = done.load(AtomicOrdering::Acquire);
                    if rng.chance(2, 3) {
                        sh.check_get(&mut rng);
                    } else {
                        sh.check_range(&mut rng);
                    }
                    if finished {
                        break;
                    }
                    mid.fetch_add(1, AtomicOrdering::Relaxed);
                }
            });
        }
        // The writer: one thread, increasing seqs, as under the engine's
        // writer mutex. `done` is set even if an insert panics.
        struct SetOnDrop<'a>(&'a AtomicBool);
        impl Drop for SetOnDrop<'_> {
            fn drop(&mut self) {
                self.0.store(true, AtomicOrdering::Release);
            }
        }
        let _done = SetOnDrop(&done);
        // Start once every reader is running, so reads overlap the inserts.
        while ready.load(AtomicOrdering::Acquire) < readers {
            thread::yield_now();
        }
        for seq in 1..=ops {
            let (idx, kind, v) = op(seed, seq, keys.len());
            m.insert(&keys[idx], seq, kind, &v);
        }
    });

    // Quiescent: everything is visible, and iter() is the whole history.
    assert_eq!(m.max_seq(), ops, "{}: max_seq", sh.ctx());
    let all: Vec<Item> = m.iter().collect();
    assert_eq!(all.len(), sorted.len(), "{}: iter length", sh.ctx());
    for (g, &(i, s)) in all.iter().zip(&sorted) {
        assert!(
            g.0 == keys[i] && g.1 == s,
            "{}: iter order: got ({}, {}), want ({}, {s})",
            sh.ctx(),
            show(&g.0),
            g.1,
            show(&keys[i])
        );
    }
    for k in keys.iter().chain(&probes) {
        for snap in [0, 1, ops / 2, ops, MAX_SEQ] {
            assert_eq!(
                m.get(k, snap),
                sh.model_get(k, snap),
                "{}: final get({}, {snap})",
                sh.ctx(),
                show(k)
            );
        }
    }
    eprintln!(
        "seed {seed}: {} reads overlapped the writer",
        mid_write_reads.load(AtomicOrdering::Relaxed)
    );
}

#[test]
fn concurrent_insert_get_and_range_match_the_model() {
    let ops = env_u64("GLUON_MEMTABLE_STRESS_OPS", 50_000);
    let readers = env_u64("GLUON_MEMTABLE_STRESS_READERS", 4) as usize;
    for seed in seeds(4) {
        let run = std::panic::catch_unwind(|| run_seed(seed, ops, readers));
        if let Err(e) = run {
            let text = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                .unwrap_or_default();
            panic!("seed {seed} failed (replay with GLUON_MEMTABLE_SEED={seed}): {text}");
        }
    }
}

/// Requirement 2: guards must not outlive a read call. An epoch guard is
/// not `Send`, so iterators that are `Send + 'static` cannot be holding one
/// between calls. The memtable itself stays `Send + Sync`.
#[test]
fn iterators_and_the_memtable_hold_no_guard_across_calls() {
    fn shared<T: Send + Sync + 'static>() {}
    fn owned<T: Send + 'static>() {}
    shared::<Memtable>();
    owned::<MemRange>();
    owned::<MemIter>();

    // And an open iterator can move to another thread mid-stream.
    let m = Arc::new(Memtable::new());
    for i in 0..300u64 {
        m.insert(&i.to_be_bytes(), i + 1, Kind::Value, b"v");
    }
    let mut it = m.range(b"");
    let first: Vec<_> = it.by_ref().take(100).collect();
    let rest: Vec<_> = thread::spawn(move || it.collect::<Vec<_>>())
        .join()
        .expect("iterator thread");
    assert_eq!(first.len() + rest.len(), 300);
    assert_eq!(rest[0].0, 100u64.to_be_bytes().to_vec());
}
