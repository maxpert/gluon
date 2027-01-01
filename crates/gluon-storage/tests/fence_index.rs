//! The fence index gives exactly the results of `partition_point` over the index entries, at every
//! SIMD level.
//!
//! The oracle is a plain binary search: `partition_point(|k| k < key)`.
//!
//! Key sets: shapes 1 (16 random bytes), 2 (big-endian `2i` then 8 zero
//! bytes) and 3 (`tenantTTT:entityEEEEE:IIIIIIII`), `FF` runs (heads equal
//! to `HEAD_PAD`), keys that differ only by trailing zero bytes (equal
//! zero-padded heads), prefix chains, long shared prefixes, keys equal in
//! their first 8 and 16 bytes after the prefix, keys of `MAX_KEY_LEN`, one
//! key thousands of times, and 1 to 100,000 entries, including every
//! 16-ary tree boundary (16^k - 1, 16^k, 16^k + 1).
//!
//! Probes: every entry; neighbours of every entry (extended by `00`, `FF` and an
//! `FF` run, truncated, decremented, incremented, changed at byte 8); keys
//! before the first entry and after the last; the common prefix and keys
//! that leave it in both directions.
//!
//! Every check runs at every SIMD level this CPU has (`Kernels::for_level`)
//! against the same oracle, so the levels agree with each other and with
//! scalar.
//!
//! Seeds: `GLUON_FENCE_SEEDS` (default 16) sets how many seeds the random
//! sets run; `GLUON_FENCE_SEED=n` replays one. Every failure prints its seed
//! (fixed sets print their name).
//!
//! The keys a fence is built over never decrease; unordered input is not tested. An
//! empty index answers 0, as `partition_point` does.

use std::fmt::Write as _;

use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::fence::{FenceIndex, FenceKeys};
use gluon_storage::fs::SimRng;

/// The largest key the engine accepts: 1 KiB. Written out rather than taken from `key::MAX_KEY_LEN`
/// so that the maximum-size scenarios pin the limit.
const MAX_KEY_LEN: usize = 1024;

// ───────────────────────────── harness ─────────────────────────────

const DEFAULT_SEEDS: u64 = 16;

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

/// Seeds to run: `GLUON_FENCE_SEED` replays one, else `0..GLUON_FENCE_SEEDS`.
fn seeds() -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_FENCE_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_FENCE_SEEDS").unwrap_or(DEFAULT_SEEDS)).collect()
}

/// Every kernel table this CPU supports, scalar first.
fn all_kernels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).expect("available level"))
        .collect()
}

fn show(k: &[u8]) -> String {
    let mut s = String::new();
    let shown = k.len().min(40);
    for b in &k[..shown] {
        let _ = write!(s, "{b:02x}");
    }
    if k.len() > shown {
        let _ = write!(s, "..({} B)", k.len());
    }
    if s.is_empty() {
        s.push_str("<empty>");
    }
    s
}

/// Index keys in order; a key may repeat.
#[derive(Debug, Clone)]
struct Entries(Vec<Vec<u8>>);

impl FenceKeys for Entries {
    fn count(&self) -> usize {
        self.0.len()
    }
    fn key(&self, i: usize) -> &[u8] {
        &self.0[i]
    }
}

impl Entries {
    /// Sorts `v`.
    fn new(mut v: Vec<Vec<u8>>) -> Entries {
        v.sort();
        Entries(v)
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    /// The common prefix of every user key.
    fn common_prefix(&self) -> Vec<u8> {
        match (self.0.first(), self.0.last()) {
            (Some(a), Some(b)) => {
                let n = a.iter().zip(b).take_while(|(x, y)| x == y).count();
                a[..n].to_vec()
            }
            _ => Vec::new(),
        }
    }
}

fn oracle_seek(e: &Entries, key: &[u8]) -> usize {
    e.0.partition_point(|k| k.as_slice() < key)
}

/// Keys next to `k` in byte order.
fn neighbours(k: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::with_capacity(9);
    let with = |tail: &[u8]| {
        let mut v = k.to_vec();
        v.extend_from_slice(tail);
        v
    };
    out.push(with(&[0x00]));
    out.push(with(&[0xFF]));
    out.push(with(&[0xFF; 9]));
    if let Some((&last, init)) = k.split_last() {
        out.push(init.to_vec());
        out.push(k[..k.len() / 2].to_vec());
        if last > 0 {
            let mut v = init.to_vec();
            v.push(last - 1);
            v.extend_from_slice(&[0xFF; 5]);
            out.push(v);
        }
        if last < 0xFF {
            let mut v = init.to_vec();
            v.push(last + 1);
            out.push(v);
        }
    }
    // A change at byte 8: just past an 8-byte head when the prefix is empty.
    if k.len() > 8 {
        let mut v = k.to_vec();
        v[8] = v[8].wrapping_add(1);
        out.push(v);
    }
    out
}

/// Probes for `e`: global edges, and every entry (or `budget` sampled
/// entries plus the first and last 17) with its neighbours.
fn probes(e: &Entries, rng: &mut SimRng, budget: usize) -> Vec<Vec<u8>> {
    let n = e.len();
    let mut keys: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x00],
        vec![0x01],
        vec![0x80],
        vec![0xFF],
        vec![0xFF; 4],
        vec![0xFF; 8],
        vec![0xFF; 9],
        vec![0xFF; 70],
    ];
    if n > 0 {
        let tcp = e.common_prefix();
        keys.extend(neighbours(&tcp));
        keys.push(tcp.clone());
        keys.extend(neighbours(&e.0[0]));
        keys.extend(neighbours(&e.0[n - 1]));
        keys.push(e.0[0].clone());
        keys.push(e.0[n - 1].clone());
        let mut past = e.0[n - 1].clone();
        past.extend_from_slice(&[0xFF; 17]);
        keys.push(past);
    }
    let idxs: Vec<usize> = if n <= budget {
        (0..n).collect()
    } else {
        let mut v: Vec<usize> = (0..17).chain(n - 17..n).collect();
        v.extend((0..budget).map(|_| rng.below(n as u64) as usize));
        v
    };
    for i in idxs {
        keys.push(e.0[i].clone());
        keys.extend(neighbours(&e.0[i]));
    }
    keys
}

/// Checks `fence` (built over `e`) against the oracle for every probe, at
/// every SIMD level.
fn check_probes(ctx: &str, e: &Entries, fence: &FenceIndex, probes: &[Vec<u8>]) {
    assert_eq!(fence.len(), e.len(), "{ctx}: len");
    assert_eq!(fence.is_empty(), e.len() == 0, "{ctx}: is_empty");
    for k in all_kernels() {
        let level = k.level();
        for key in probes {
            let got = fence.search_seek(e, key, k);
            let want = oracle_seek(e, key);
            if got != want {
                panic!(
                    "{ctx}: level {level}: search_seek(key {}) = {got}, partition_point = \
                     {want} ({} entries; entry there: {})",
                    show(key),
                    e.len(),
                    describe(e, want),
                );
            }
        }
    }
}

fn describe(e: &Entries, i: usize) -> String {
    match e.0.get(i) {
        Some(k) => format!("#{i} ({})", show(k)),
        None => format!("#{i} (past the end)"),
    }
}

/// Builds the fence over `e` and checks it with generated probes.
fn check_set(ctx: &str, e: &Entries, rng: &mut SimRng, budget: usize) {
    let fence = FenceIndex::build(e);
    let p = probes(e, rng, budget);
    check_probes(ctx, e, &fence, &p);
}

// ───────────────────────────── key shapes ─────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// Shape 1: 16 random bytes.
    Random16,
    /// Shape 2: big-endian `2i`, then 8 zero bytes.
    Seq2,
    /// Shape 3: `tenantTTT:entityEEEEE:IIIIIIII`.
    Tenant3,
    /// Runs of `FF` with an odd byte inside or after.
    FfRuns,
    /// A long seeded prefix and a short suffix over a tiny alphabet.
    SharedPrefix,
    /// A few bases followed by zero bytes.
    ZeroTails,
    /// Any of the above, per key.
    Mixed,
}

const SHAPES: [Shape; 7] = [
    Shape::Random16,
    Shape::Seq2,
    Shape::Tenant3,
    Shape::FfRuns,
    Shape::SharedPrefix,
    Shape::ZeroTails,
    Shape::Mixed,
];

fn shape2(i: u64) -> Vec<u8> {
    let mut k = (2 * i).to_be_bytes().to_vec();
    k.extend_from_slice(&[0; 8]);
    k
}

fn shape3(t: u64, e: u64, id: u64) -> Vec<u8> {
    format!("tenant{t:03}:entity{e:05}:{id:08}").into_bytes()
}

fn rand_bytes(rng: &mut SimRng, n: usize) -> Vec<u8> {
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

/// One key of `shape`. `prefix` is the seed's shared prefix; `span` scales
/// the shape-2 and shape-3 key spaces.
fn gen_key(rng: &mut SimRng, shape: Shape, prefix: &[u8], span: u64) -> Vec<u8> {
    let tiny = [0x00u8, 0x01, b'a', 0xFE, 0xFF];
    match shape {
        Shape::Random16 => rand_bytes(rng, 16),
        Shape::Seq2 => shape2(rng.below(4 * span + 4)),
        Shape::Tenant3 => shape3(rng.below(100), rng.below(span / 16 + 2), rng.below(16)),
        Shape::FfRuns => {
            let mut k = vec![0xFF; rng.below(20) as usize];
            if rng.chance(2, 3) {
                k.push(tiny[rng.below(5) as usize]);
            }
            if rng.chance(1, 2) {
                k.extend(std::iter::repeat_n(0xFF, rng.below(12) as usize));
            }
            k
        }
        Shape::SharedPrefix => {
            let mut k = prefix.to_vec();
            for _ in 0..rng.below(13) {
                k.push(tiny[rng.below(5) as usize]);
            }
            k
        }
        Shape::ZeroTails => {
            let bases: [&[u8]; 5] = [b"", b"a", b"ab", b"abcdefgh", b"\xFF\xFF\xFF\xFF"];
            let mut k = bases[rng.below(5) as usize].to_vec();
            k.extend(std::iter::repeat_n(0u8, rng.below(20) as usize));
            if rng.chance(1, 4) {
                k.push(1);
            }
            k
        }
        Shape::Mixed => {
            let s = SHAPES[rng.below(6) as usize];
            gen_key(rng, s, prefix, span)
        }
    }
}

/// `n` index entries of `shape`: most keys once, some several times.
fn gen_set(rng: &mut SimRng, shape: Shape, n: usize) -> Entries {
    let plen = 1 + rng.below(300) as usize;
    let prefix = rand_bytes(rng, plen);
    let span = n as u64;
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        let k = gen_key(rng, shape, &prefix, span);
        let times = if rng.chance(3, 4) {
            1
        } else {
            2 + rng.below(5)
        };
        v.extend((0..times).map(|_| k.clone()));
    }
    v.truncate(n);
    Entries::new(v)
}

// ───────────────────────────── random sets ─────────────────────────────

/// Random sets of every shape and size from 1 to a few thousand entries, all probes, every level.
#[test]
fn random_sets_match_partition_point() {
    let sizes = [1usize, 2, 3, 15, 16, 17, 31, 33, 255, 256, 257, 1000, 4097];
    for seed in seeds() {
        let mut rng = SimRng::new(seed ^ 0xFE4C_E017);
        for shape in SHAPES {
            let n = if rng.chance(1, 2) {
                sizes[rng.below(sizes.len() as u64) as usize]
            } else {
                1 + rng.below(600) as usize
            };
            let e = gen_set(&mut rng, shape, n);
            let ctx = format!("seed {seed}: shape {shape:?}, {} entries", e.len());
            check_set(&ctx, &e, &mut rng, 2000);
        }
    }
}

/// The top of the range: 100,000 entries of shapes 1-3, with sampled probes.
#[test]
fn hundred_thousand_entries() {
    for shape in [Shape::Random16, Shape::Seq2, Shape::Tenant3] {
        let mut rng = SimRng::new(0x100_000 ^ shape as u64);
        let e = gen_set(&mut rng, shape, 100_000);
        assert!(e.len() > 90_000, "shape {shape:?}: {} entries", e.len());
        let ctx = format!("100k: shape {shape:?}, {} entries", e.len());
        check_set(&ctx, &e, &mut rng, 15_000);
    }
}

/// Every 16-ary tree boundary up to three levels and past, on shape-2 keys
/// (the last key of each 32-key block), and on shape-1 keys.
#[test]
fn tree_size_boundaries() {
    let sizes = [
        1usize, 2, 15, 16, 17, 255, 256, 257, 4095, 4096, 4097, 65535, 65536, 65537,
    ];
    for n in sizes {
        let e = Entries::new((0..n as u64).map(|i| shape2(32 * i + 31)).collect());
        let mut rng = SimRng::new(n as u64);
        check_set(&format!("shape 2, {n} entries"), &e, &mut rng, 3000);

        let mut keys: Vec<Vec<u8>> = (0..n).map(|_| rand_bytes(&mut rng, 16)).collect();
        keys.sort();
        keys.dedup();
        let e = Entries::new(keys);
        check_set(&format!("shape 1, {n} entries"), &e, &mut rng, 3000);
    }
}

// ───────────────────────────── fixed adversarial sets ─────────────────────────────

/// `partition_point` over no entries is 0, for every key.
#[test]
fn empty_index_answers_zero() {
    let e = Entries(Vec::new());
    let fence = FenceIndex::build(&e);
    let mut rng = SimRng::new(0);
    check_probes("empty", &e, &fence, &probes(&e, &mut rng, 0));
}

/// One entry, for edge keys.
#[test]
fn single_entry() {
    let keys: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x00],
        vec![0x7F],
        vec![0xFF],
        vec![0xFF; 4],
        vec![0xFF; 8],
        vec![0xFF; 9],
        b"tenant042:entity00042:00000016".to_vec(),
        vec![0xAB; MAX_KEY_LEN],
    ];
    for k in keys {
        let ctx = format!("single ({})", show(&k));
        check_set(&ctx, &Entries(vec![k]), &mut SimRng::new(0), 1);
    }
}

/// One key 5,000 times: every head ties, and the first of them is found.
#[test]
fn one_key_many_times() {
    for k in [
        b"k".to_vec(),
        vec![0xFF; 12],
        vec![],
        b"tenant001:entity00001:00000001".to_vec(),
    ] {
        let e = Entries(vec![k.clone(); 5000]);
        let fence = FenceIndex::build(&e);
        let mut p = neighbours(&k);
        p.push(k.clone());
        check_probes(&format!("one key {} many times", show(&k)), &e, &fence, &p);
    }
}

/// `FF` runs: heads of `FF FF FF FF` equal the pad value of unused lanes,
/// and longer runs tie on 8 bytes too.
#[test]
fn ff_runs() {
    let mut keys = Vec::new();
    for n in 0..=40 {
        let run = vec![0xFF; n];
        keys.push(run.clone());
        for b in [0x00, 0x01, 0x7F, 0xFE] {
            let mut k = run.clone();
            k.push(b);
            keys.push(k.clone());
            k.extend_from_slice(&[0xFF; 3]);
            keys.push(k);
        }
    }
    keys.sort();
    keys.dedup();
    // Every size from 1 to the whole set, so the pad lanes of partial
    // nodes meet `FF` heads at every position.
    for n in (1..=keys.len()).step_by(7).chain([keys.len()]) {
        let e = Entries::new(keys[keys.len() - n..].to_vec());
        let mut rng = SimRng::new(n as u64);
        check_set(&format!("FF runs, last {n} keys"), &e, &mut rng, usize::MAX);
    }
}

/// Keys that differ only by trailing zero bytes have equal zero-padded
/// heads: `ab`, `ab\0`, `ab\0\0`, ...
#[test]
fn zero_tails() {
    let mut keys = Vec::new();
    for base in [
        &b""[..],
        b"ab",
        b"abcdefgh",
        b"\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF",
    ] {
        for n in 0..24 {
            let mut k = base.to_vec();
            k.extend(std::iter::repeat_n(0u8, n));
            keys.push(k.clone());
            k.push(1);
            keys.push(k);
        }
    }
    keys.sort();
    keys.dedup();
    let e = Entries::new(keys);
    let mut rng = SimRng::new(7);
    check_set("zero tails", &e, &mut rng, usize::MAX);
}

/// `a`, `aa`, `aaa`, ...: each key is a prefix of the next.
#[test]
fn prefix_chain() {
    let keys: Vec<Vec<u8>> = (0..300).map(|n| vec![b'a'; n]).collect();
    let e = Entries::new(keys);
    let mut rng = SimRng::new(8);
    check_set("prefix chain", &e, &mut rng, usize::MAX);
}

/// A 1,000-byte shared prefix, and keys equal in their first 8 and 16
/// bytes after it, so 8-byte heads tie.
#[test]
fn long_shared_prefix_and_tied_heads() {
    let mut rng = SimRng::new(9);
    let prefix = rand_bytes(&mut rng, 1000);
    for same in [0usize, 4, 8, 16] {
        let mut keys = Vec::new();
        for i in 0..3000u32 {
            let mut k = prefix.clone();
            k.extend(std::iter::repeat_n(b'x', same));
            k.extend_from_slice(&i.to_be_bytes());
            keys.push(k);
        }
        let e = Entries::new(keys);
        check_set(
            &format!("1000-byte prefix, {same} more equal bytes"),
            &e,
            &mut rng,
            usize::MAX,
        );
    }
}

/// Keys of `MAX_KEY_LEN` (1 KiB) bytes: the common prefix is up to the
/// whole key when all keys are equal.
#[test]
fn max_len_keys() {
    let base = vec![0x5A; MAX_KEY_LEN];
    // Equal keys: the common prefix is the whole key.
    let e = Entries(vec![base.clone(); 40]);
    let mut rng = SimRng::new(10);
    check_set("one 1 KiB key 40 times", &e, &mut rng, usize::MAX);

    // Keys differing only in the last byte.
    let keys: Vec<Vec<u8>> = (0..40u8)
        .map(|b| {
            let mut k = base.clone();
            k[MAX_KEY_LEN - 1] = b;
            k
        })
        .collect();
    let e = Entries::new(keys);
    check_set("1 KiB keys, last byte differs", &e, &mut rng, usize::MAX);

    // Keys differing in the first byte.
    let keys: Vec<Vec<u8>> = (0..40u8)
        .map(|b| {
            let mut k = base.clone();
            k[0] = b;
            k
        })
        .collect();
    let e = Entries::new(keys);
    check_set("1 KiB keys, first byte differs", &e, &mut rng, usize::MAX);
}

/// Shape 3 as a table indexes it: every 32nd key of 100 tenants x 10 entities x 16 ids is a block's
/// last key. Probes: every stored key (even ids) and every miss (odd ids).
/// Heads here tie on 4 bytes even with node-local prefixes.
#[test]
fn shape3_as_a_table_indexes_it() {
    let mut all = Vec::new();
    for t in 0..100 {
        for en in 0..10 {
            for id in 0..16 {
                all.push(shape3(t, en, 2 * id));
            }
        }
    }
    let index: Vec<Vec<u8>> = all.iter().skip(31).step_by(32).cloned().collect();
    let e = Entries::new(index);
    let fence = FenceIndex::build(&e);
    let mut p = Vec::new();
    for t in 0..101 {
        for en in 0..11 {
            for id in 0..33 {
                p.push(shape3(t, en, id));
            }
        }
    }
    check_probes("shape 3 index", &e, &fence, &p);
}

// ───────────────────────────── SIMD levels ─────────────────────────────

/// One index, searched with every level's kernels, gives identical positions, equal to scalar's, on
/// random sets of every shape.
#[test]
fn every_simd_level_gives_identical_results() {
    let kernels = all_kernels();
    let scalar = Kernels::for_level(SimdLevel::Scalar).unwrap();
    assert_eq!(kernels[0].level(), SimdLevel::Scalar);
    for seed in seeds() {
        let mut rng = SimRng::new(seed ^ 0x51_3D);
        for shape in SHAPES {
            let n = 1 + rng.below(3000) as usize;
            let e = gen_set(&mut rng, shape, n);
            let fence = FenceIndex::build(&e);
            let p = probes(&e, &mut rng, 500);
            let base: Vec<usize> = p
                .iter()
                .map(|key| fence.search_seek(&e, key, scalar))
                .collect();
            for k in &kernels {
                for (i, key) in p.iter().enumerate() {
                    let got = fence.search_seek(&e, key, k);
                    if got != base[i] {
                        panic!(
                            "seed {seed}: shape {shape:?}: level {} gives {got}, scalar \
                             {}, for key {}",
                            k.level(),
                            base[i],
                            show(key)
                        );
                    }
                }
            }
            // And scalar agrees with the oracle.
            check_probes(&format!("seed {seed}: shape {shape:?}"), &e, &fence, &p);
        }
    }
}

// ───────────────────────────── memory ─────────────────────────────

/// The index reports its memory; a non-empty index holds some, and building is deterministic.
#[test]
fn memory_is_reported() {
    for n in [1usize, 16, 17, 4097, 100_000] {
        let e = Entries::new((0..n as u64).map(|i| shape2(32 * i + 31)).collect());
        let a = FenceIndex::build(&e);
        let b = FenceIndex::build(&e);
        assert!(a.memory_bytes() > 0, "{n} entries: memory_bytes is 0");
        assert_eq!(
            a.memory_bytes(),
            b.memory_bytes(),
            "{n} entries: two builds report different memory"
        );
        assert_eq!(a.len(), n);
        assert!(!a.is_empty());
    }
    let empty = FenceIndex::build(&Entries(Vec::new()));
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
}
