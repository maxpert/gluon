//! Slice 017, acceptance 1 and requirements 2 and 4: the fence index gives
//! exactly the results of `partition_point` over the index entries, at
//! every SIMD level.
//!
//! The oracle is the search `Table` does today (`table.rs`, `resolve_get`
//! and `resolve_seek`):
//!
//! - get: `partition_point(|(k, s)| cmp_internal(k, s, key, snapshot) == Less)`;
//! - seek: `partition_point(|(k, _)| k < key)`.
//!
//! Key sets: shapes 1 (16 random bytes), 2 (big-endian `2i` then 8 zero
//! bytes) and 3 (`tenantTTT:entityEEEEE:IIIIIIII`), `FF` runs (heads equal
//! to `HEAD_PAD`), keys that differ only by trailing zero bytes (equal
//! zero-padded heads), prefix chains, long shared prefixes, keys equal in
//! their first 8 and 16 bytes after the prefix, keys of `MAX_KEY_LEN`, one
//! key at thousands of seqs, and 1 to 100,000 entries, including every
//! 16-ary tree boundary (16^k - 1, 16^k, 16^k + 1).
//!
//! Probes: every entry at its own seq, one above and one below, 0 and
//! `MAX_SEQ`; neighbours of every entry (extended by `00`, `FF` and an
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
//! Readings of the slice these tests rely on:
//!
//! - Snapshots and seqs range over `0..=MAX_SEQ` (the table builder rejects
//!   larger seqs, and `Db` reads at most at `MAX_SEQ`).
//! - The index entries a fence is built over are strictly increasing in
//!   internal order, as `Table::open` verifies; unordered input is not
//!   tested.
//! - An empty index (which `Table::open` rejects) answers 0, as
//!   `partition_point` does.

use std::cmp::Ordering;
use std::fmt::Write as _;

use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::fence::{FenceIndex, FenceKeys};
use gluon_storage::fs::SimRng;
use gluon_storage::key::{MAX_SEQ, Seq, cmp_internal};

/// The largest key the engine accepts: 1 KiB (decision Q1, API-12;
/// slice 033 makes it engine-wide). Written out rather than taken from
/// `key::MAX_KEY_LEN` so that the maximum-size scenarios pin the limit.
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

/// Index entries `(user key, seq)`, strictly increasing in internal order.
#[derive(Debug, Clone)]
struct Entries(Vec<(Vec<u8>, Seq)>);

impl FenceKeys for Entries {
    fn count(&self) -> usize {
        self.0.len()
    }
    fn key(&self, i: usize) -> &[u8] {
        &self.0[i].0
    }
    fn seq(&self, i: usize) -> Seq {
        self.0[i].1
    }
}

impl Entries {
    /// Sorts `v` into internal order and drops duplicate `(key, seq)`s.
    fn new(mut v: Vec<(Vec<u8>, Seq)>) -> Entries {
        v.sort_by(|a, b| cmp_internal(&a.0, a.1, &b.0, b.1));
        v.dedup();
        for w in v.windows(2) {
            assert_eq!(
                cmp_internal(&w[0].0, w[0].1, &w[1].0, w[1].1),
                Ordering::Less,
                "test input not strictly increasing"
            );
        }
        Entries(v)
    }

    /// One entry per key, at seq `i + 1` for key `i` (keys sorted, unique).
    fn one_version(keys: Vec<Vec<u8>>) -> Entries {
        Entries::new(
            keys.into_iter()
                .enumerate()
                .map(|(i, k)| (k, i as Seq + 1))
                .collect(),
        )
    }

    fn len(&self) -> usize {
        self.0.len()
    }

    /// The common prefix of every user key.
    fn common_prefix(&self) -> Vec<u8> {
        match (self.0.first(), self.0.last()) {
            (Some((a, _)), Some((b, _))) => {
                let n = a.iter().zip(b).take_while(|(x, y)| x == y).count();
                a[..n].to_vec()
            }
            _ => Vec::new(),
        }
    }
}

fn oracle_get(e: &Entries, key: &[u8], snapshot: Seq) -> usize {
    e.0.partition_point(|(k, s)| cmp_internal(k, *s, key, snapshot) == Ordering::Less)
}

fn oracle_seek(e: &Entries, key: &[u8]) -> usize {
    e.0.partition_point(|(k, _)| k.as_slice() < key)
}

/// A probe: a key and the snapshot of its get search (seek ignores it).
type Probe = (Vec<u8>, Seq);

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

/// Snapshots around `s`.
fn snaps_around(s: Seq) -> [Seq; 5] {
    [s, s.saturating_sub(1), (s + 1).min(MAX_SEQ), 0, MAX_SEQ]
}

/// Probes for `e`: global edges, and every entry (or `budget` sampled
/// entries plus the first and last 17) with its neighbours.
fn probes(e: &Entries, rng: &mut SimRng, budget: usize) -> Vec<Probe> {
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
        keys.extend(neighbours(&e.0[0].0));
        keys.extend(neighbours(&e.0[n - 1].0));
        keys.push(e.0[0].0.clone());
        keys.push(e.0[n - 1].0.clone());
        let mut past = e.0[n - 1].0.clone();
        past.extend_from_slice(&[0xFF; 17]);
        keys.push(past);
    }
    let mut out: Vec<Probe> = Vec::new();
    for k in keys {
        for s in [0, 1, MAX_SEQ / 2, MAX_SEQ - 1, MAX_SEQ] {
            out.push((k.clone(), s));
        }
    }
    let idxs: Vec<usize> = if n <= budget {
        (0..n).collect()
    } else {
        let mut v: Vec<usize> = (0..17).chain(n - 17..n).collect();
        v.extend((0..budget).map(|_| rng.below(n as u64) as usize));
        v
    };
    for i in idxs {
        let (k, s) = &e.0[i];
        for snap in snaps_around(*s) {
            out.push((k.clone(), snap));
        }
        for nk in neighbours(k) {
            let snap = match rng.below(4) {
                0 => 0,
                1 => *s,
                2 => MAX_SEQ,
                _ => rng.below(MAX_SEQ + 1),
            };
            out.push((nk, snap));
        }
    }
    out
}

/// Checks `fence` (built over `e`) against the oracle for every probe, at
/// every SIMD level.
fn check_probes(ctx: &str, e: &Entries, fence: &FenceIndex, probes: &[Probe]) {
    assert_eq!(fence.len(), e.len(), "{ctx}: len");
    assert_eq!(fence.is_empty(), e.len() == 0, "{ctx}: is_empty");
    for k in all_kernels() {
        let level = k.level();
        for (key, snap) in probes {
            let got = fence.search_get(e, key, *snap, k);
            let want = oracle_get(e, key, *snap);
            if got != want {
                panic!(
                    "{ctx}: level {level}: search_get(key {}, snapshot {snap}) = {got}, \
                     partition_point = {want} ({} entries; entry there: {})",
                    show(key),
                    e.len(),
                    describe(e, want),
                );
            }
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
        Some((k, s)) => format!("#{i} ({}, seq {s})", show(k)),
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

/// A seq: mostly random, sometimes an edge value.
fn gen_seq(rng: &mut SimRng) -> Seq {
    match rng.below(8) {
        0 => 0,
        1 => MAX_SEQ,
        2 => MAX_SEQ - rng.below(4),
        3 => rng.below(10),
        _ => rng.below(MAX_SEQ + 1),
    }
}

/// About `n` index entries of `shape`: most keys once, some at several
/// seqs (a key whose versions span blocks).
fn gen_set(rng: &mut SimRng, shape: Shape, n: usize) -> Entries {
    let plen = 1 + rng.below(300) as usize;
    let prefix = rand_bytes(rng, plen);
    let span = n as u64;
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        let k = gen_key(rng, shape, &prefix, span);
        let versions = if rng.chance(3, 4) {
            1
        } else {
            2 + rng.below(5)
        };
        for _ in 0..versions {
            v.push((k.clone(), gen_seq(rng)));
        }
    }
    v.truncate(n);
    Entries::new(v)
}

// ───────────────────────────── random sets ─────────────────────────────

/// Acceptance 1: random sets of every shape and size from 1 to a few
/// thousand entries, all probes, every level.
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

/// Acceptance 1, at the top of the range: 100,000 entries of shapes 1-3,
/// with sampled probes.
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
        let e = Entries::one_version((0..n as u64).map(|i| shape2(32 * i + 31)).collect());
        let mut rng = SimRng::new(n as u64);
        check_set(&format!("shape 2, {n} entries"), &e, &mut rng, 3000);

        let mut keys: Vec<Vec<u8>> = (0..n).map(|_| rand_bytes(&mut rng, 16)).collect();
        keys.sort();
        keys.dedup();
        let e = Entries::one_version(keys);
        check_set(&format!("shape 1, {n} entries"), &e, &mut rng, 3000);
    }
}

// ───────────────────────────── fixed adversarial sets ─────────────────────────────

/// `partition_point` over no entries is 0, for every key and snapshot.
#[test]
fn empty_index_answers_zero() {
    let e = Entries(Vec::new());
    let fence = FenceIndex::build(&e);
    let mut rng = SimRng::new(0);
    check_probes("empty", &e, &fence, &probes(&e, &mut rng, 0));
}

/// One entry, for edge keys and every snapshot around its seq.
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
        for s in [0, 1, 77, MAX_SEQ - 1, MAX_SEQ] {
            let e = Entries(vec![(k.clone(), s)]);
            let mut rng = SimRng::new(s);
            check_set(&format!("single ({}, {s})", show(&k)), &e, &mut rng, 1);
        }
    }
}

/// Requirement 2: a key that ends several blocks, at several seqs (its
/// versions span blocks). Probes at every snapshot from 0 to past the
/// largest seq land on the right block; so do the keys around it, the key
/// before the first block and after the last.
#[test]
fn block_boundary_at_several_seqs() {
    let k = b"boundary".to_vec();
    let mut v = vec![(b"a".to_vec(), 5), (b"boundar".to_vec(), 3)];
    for s in [100, 50, 49, 10, 1, 0] {
        v.push((k.clone(), s));
    }
    v.push((b"boundary\x00".to_vec(), 7));
    v.push((b"z".to_vec(), 2));
    let e = Entries::new(v);
    let fence = FenceIndex::build(&e);

    let mut p: Vec<Probe> = Vec::new();
    for key in [
        &b""[..],
        b"a",
        b"boundar",
        b"boundary",
        b"boundary\x00",
        b"boundarz",
        b"z",
        b"z\x00",
    ] {
        for s in (0..=102).chain([MAX_SEQ - 1, MAX_SEQ]) {
            p.push((key.to_vec(), s));
        }
    }
    check_probes("boundary at several seqs", &e, &fence, &p);

    // Spot checks of the oracle itself, so this test pins the rule too.
    let first_k = e.0.iter().position(|(x, _)| *x == k).unwrap();
    assert_eq!(oracle_get(&e, &k, MAX_SEQ), first_k);
    assert_eq!(oracle_get(&e, &k, 100), first_k);
    assert_eq!(oracle_get(&e, &k, 99), first_k + 1);
    assert_eq!(oracle_get(&e, &k, 50), first_k + 1);
    assert_eq!(oracle_get(&e, &k, 0), first_k + 5);
    assert_eq!(oracle_seek(&e, &k), first_k);
}

/// One user key at 5,000 seqs: every head ties, and only the seq decides.
/// Probes at each seq, between seqs and past both ends.
#[test]
fn one_key_many_seqs() {
    for k in [
        b"k".to_vec(),
        vec![0xFF; 12],
        vec![],
        b"tenant001:entity00001:00000001".to_vec(),
    ] {
        let mut v: Vec<(Vec<u8>, Seq)> = (0..5000u64).map(|i| (k.clone(), 3 * i + 2)).collect();
        v.push((k.clone(), MAX_SEQ));
        let e = Entries::new(v);
        let fence = FenceIndex::build(&e);
        let mut p: Vec<Probe> = Vec::new();
        for s in (0..15_010u64).chain([MAX_SEQ - 1, MAX_SEQ]) {
            p.push((k.clone(), s));
        }
        for nk in neighbours(&k) {
            p.push((nk.clone(), 0));
            p.push((nk, MAX_SEQ));
        }
        check_probes(
            &format!("one key {} at many seqs", show(&k)),
            &e,
            &fence,
            &p,
        );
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
        let e = Entries::one_version(keys[keys.len() - n..].to_vec());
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
    let e = Entries::one_version(keys);
    let mut rng = SimRng::new(7);
    check_set("zero tails", &e, &mut rng, usize::MAX);
}

/// `a`, `aa`, `aaa`, ...: each key is a prefix of the next.
#[test]
fn prefix_chain() {
    let keys: Vec<Vec<u8>> = (0..300).map(|n| vec![b'a'; n]).collect();
    let e = Entries::one_version(keys);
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
        let e = Entries::one_version(keys);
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
    // Equal keys at several seqs: the common prefix is the whole key.
    let e = Entries::new((0..40).map(|s| (base.clone(), s * 7)).collect());
    let mut rng = SimRng::new(10);
    check_set("one 1 KiB key at 40 seqs", &e, &mut rng, usize::MAX);

    // Keys differing only in the last byte.
    let keys: Vec<Vec<u8>> = (0..40u8)
        .map(|b| {
            let mut k = base.clone();
            k[MAX_KEY_LEN - 1] = b;
            k
        })
        .collect();
    let e = Entries::one_version(keys);
    check_set("1 KiB keys, last byte differs", &e, &mut rng, usize::MAX);

    // Keys differing in the first byte.
    let keys: Vec<Vec<u8>> = (0..40u8)
        .map(|b| {
            let mut k = base.clone();
            k[0] = b;
            k
        })
        .collect();
    let e = Entries::one_version(keys);
    check_set("1 KiB keys, first byte differs", &e, &mut rng, usize::MAX);
}

/// Shape 3 as a table indexes it: every 32nd key of 100 tenants x 10
/// entities x 16 ids is a block's last key. Probes: every stored key (even
/// ids) and every miss (odd ids), at three snapshots. Heads here tie on 4
/// bytes even with node-local prefixes (P1).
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
    let e = Entries::one_version(index);
    let fence = FenceIndex::build(&e);
    let mut p: Vec<Probe> = Vec::new();
    for t in 0..101 {
        for en in 0..11 {
            for id in 0..33 {
                let k = shape3(t, en, id);
                p.push((k.clone(), MAX_SEQ));
                p.push((k.clone(), 0));
                p.push((k, (t * 11 + en) * 16 + id / 2 + 1));
            }
        }
    }
    check_probes("shape 3 index", &e, &fence, &p);
}

// ───────────────────────────── SIMD levels ─────────────────────────────

/// Requirement 4: one index, searched with every level's kernels, gives
/// identical positions, equal to scalar's, on random sets of every shape.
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
            let base: Vec<(usize, usize)> = p
                .iter()
                .map(|(k, s)| {
                    (
                        fence.search_get(&e, k, *s, scalar),
                        fence.search_seek(&e, k, scalar),
                    )
                })
                .collect();
            for k in &kernels {
                for (i, (key, s)) in p.iter().enumerate() {
                    let got = (
                        fence.search_get(&e, key, *s, k),
                        fence.search_seek(&e, key, k),
                    );
                    if got != base[i] {
                        panic!(
                            "seed {seed}: shape {shape:?}: level {} gives {got:?}, scalar \
                             {:?}, for key {} snapshot {s}",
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

/// Requirement 3: the index reports its memory; a non-empty index holds
/// some, and building is deterministic.
#[test]
fn memory_is_reported() {
    for n in [1usize, 16, 17, 4097, 100_000] {
        let e = Entries::one_version((0..n as u64).map(|i| shape2(32 * i + 31)).collect());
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
