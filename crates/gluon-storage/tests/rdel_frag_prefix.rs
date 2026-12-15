//! Slice 049b, §5 bench ruling B1: `heads` and the fence of a `FragList`,
//! and of `MemFrags`'s top level, are built past `cp`, the common prefix
//! length of the starts (of the first and last start, as they are
//! sorted). `cover` compares the key's first `cp` bytes with the shared
//! prefix once: below it, the key is before every start; above it, at or
//! after the last start; equal, the search runs on the rest. A key shorter
//! than `cp` is settled by the same compare.
//!
//! B1 is a speed change, so every test here also passes before it: each
//! one compares `cover` (and `cover_with` at every available SIMD level)
//! with the brute-force oracle `Raw` on inputs where a wrong prefix skip
//! gives a wrong answer:
//!
//! - **Shared prefixes** of 0, 1, 7, 8, 9, 15, 16, 17, 40 and 1,000 bytes
//!   (around one and two 8-byte heads, long, and near `MAX_KEY_LEN`), of
//!   random edge bytes, all `FF`, all `00`, or the bench shape (`k000…`).
//!   The first start is the prefix itself or the prefix `‖ 00` and the last
//!   the prefix `‖ FF FF FF x`, so the starts' common prefix is exactly the
//!   prefix (asserted); the starts between are short dense suffixes (some
//!   prefixes of others, and heads that tie on zero padding), suffixes that
//!   tie on their first 8 bytes past the prefix, and random ones.
//! - **Sizes** at or below 16 fragments (`rank16_u64`) and above (fence).
//! - **Ends:** touching, single-key gaps, and a last fragment unbounded,
//!   ending inside the prefix, or ending above it.
//! - **Probes:** every prefix of the shared prefix (keys shorter than
//!   `cp`), the prefix itself, keys diverging inside it below and above
//!   (with and without a tail), keys diverging right after it, every bound
//!   and its neighbours, `""` and `FF × 1,024`.
//! - **Snapshots:** latest and snapshot readers (every sequence `± 1`).
//! - Built by `FragListBuilder` (`builder_lists_with_shared_prefixes`) and
//!   by `insert` (`insert_lists_with_shared_prefixes`, also compared with
//!   the oracle's canonical list).
//! - **`MemFrags`** (`memfrags_top_prefix_stays_and_shrinks`): one leaf;
//!   many leaves inside the prefix (the top `cp` stays); a range diverging
//!   below inside the prefix (it shrinks); ranges above the prefix that open
//!   a new last leaf; a range with another first byte (it shrinks to 0);
//!   a wide range. After every insert the new value and the previous one
//!   (unchanged) answer as the oracle, and at the end every value kept.
//! - `prefix_divergence` (`rdel_util::named`, also the canaries'
//!   `PrefixShortKey` and `PrefixAboveAsBelow`): the fixed case.
//!
//! - **Reach:** each seed asserts its probes reached every case of the
//!   skip, and one non-empty prefix length per seed (rotating with the
//!   seed) reaches all of them by construction, asserted on its own: it
//!   takes the bench-shape prefix (keys exist below and above it), its
//!   first start is the prefix itself (so keys shorter than `cp` meet a
//!   first start equal to the prefix), and keys above the prefix are
//!   covered. The insert test makes its wide range unbounded and adds
//!   single-key ranges at the prefix and at the family's largest key; the
//!   `MemFrags` test makes the family's first key the prefix (its
//!   unbounded tail covers the keys above).
//!
//! Seeds: `GLUON_RDEL_SEEDS` (default 16), `GLUON_RDEL_SEED=n` replays one.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_frag_prefix`.

mod rdel_util;

use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::fs::SimRng;
use gluon_storage::key::MAX_SEQ;
use gluon_storage::range_del::{FragList, MemFrags, Seq};

use rdel_util::oracle::{Frag, Raw, Tomb, show};
use rdel_util::{
    assert_frags_eq, build, build_by_insert, check_list, common_prefix, for_each_seed, frags_of,
    gens, list_cp, named, seeds_or, sweep_raw,
};

/// Default seeds per test (each seed runs every prefix length).
const SEEDS: u64 = 16;

/// The shared-prefix lengths of B1's tests.
const PREFIX_LENS: [usize; 10] = [0, 1, 7, 8, 9, 15, 16, 17, 40, 1000];

/// Fragment counts: `rank16_u64` at 16 or fewer, the fence above.
const SIZES: [usize; 7] = [1, 2, 5, 16, 17, 40, 300];

fn levels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).expect("available level has a table"))
        .collect()
}

/// The leaves' first starts' common prefix length (B1's top-level `cp`).
fn top_cp(m: &MemFrags) -> usize {
    let lv = m.leaves();
    match lv.len() {
        0 => 0,
        n => common_prefix(lv[0].start(0), lv[n - 1].start(0)),
    }
}

/// A prefix of `p` bytes, by `mode`: random edge bytes, all `FF`, all
/// `00`, or the bench shape (`k` then `0`s).
fn prefix_of(rng: &mut SimRng, p: usize, mode: u64) -> Vec<u8> {
    match mode % 4 {
        0 => (0..p)
            .map(|_| [0x00, 0x01, 0x61, 0x7F, 0x80, 0xFE, 0xFF][rng.below(7) as usize])
            .collect(),
        1 => vec![0xFF; p],
        2 => vec![0x00; p],
        _ => (0..p).map(|i| if i == 0 { b'k' } else { b'0' }).collect(),
    }
}

fn cat(a: &[u8], b: &[u8]) -> Vec<u8> {
    a.iter().chain(b).copied().collect()
}

/// `k ‖ 00`.
fn tight(k: &[u8]) -> Vec<u8> {
    cat(k, &[0])
}

/// The smallest key above every key that starts with `prefix`; `None` when
/// the prefix is empty or all `FF`.
fn above_prefix(prefix: &[u8]) -> Option<Vec<u8>> {
    let j = prefix.iter().rposition(|&b| b < 0xFF)?;
    let mut k = prefix[..j].to_vec();
    k.push(prefix[j] + 1);
    Some(k)
}

/// A key below every key that starts with `prefix`, diverging from it at
/// its last byte above `00` (so as deep inside it as possible); `None`
/// when the prefix is all `00`.
fn below_prefix(prefix: &[u8]) -> Option<Vec<u8>> {
    let j = prefix.iter().rposition(|&b| b > 0)?;
    let mut k = prefix[..j].to_vec();
    k.push(prefix[j] - 1);
    k.extend([0xFF, 0x80]);
    Some(k)
}

/// `n` sorted distinct keys sharing exactly `prefix` (for `n >= 2`): the
/// smallest `prefix` or `prefix ‖ 00`, the largest `prefix ‖ FF FF FF x`
/// (`x < FF`), and between them `prefix ‖ s` with `s[0] < FF`: short dense
/// suffixes (prefixes of one another; heads that tie on zero padding),
/// suffixes tying on their first 8 bytes past the prefix, random ones.
fn family(rng: &mut SimRng, prefix: &[u8], n: usize) -> Vec<Vec<u8>> {
    let lo = if rng.chance(1, 2) {
        prefix.to_vec()
    } else {
        tight(prefix)
    };
    let hi = cat(prefix, &[0xFF, 0xFF, 0xFF, rng.below(0xFF) as u8]);
    if n <= 1 {
        return vec![if rng.chance(1, 2) { lo } else { hi }];
    }
    let tie: [u8; 8] = [0x80, 0x00, 0xFF, 0x00, 0x61, 0x7F, 0x01, 0xFE];
    let mut v = vec![lo.clone(), hi];
    let mut tries = 0;
    while v.len() < n && tries < 100 * n {
        tries += 1;
        let first = [0x00, 0x01, 0x61, 0x7F, 0x80, 0xFE][rng.below(6) as usize];
        let mut s = vec![first];
        match rng.below(3) {
            0 => {
                for _ in 0..rng.below(3) {
                    s.push([0x00, 0x61, 0xFF][rng.below(3) as usize]);
                }
            }
            1 => {
                s = tie.to_vec();
                for _ in 0..1 + rng.below(4) {
                    s.push(rng.below(256) as u8);
                }
            }
            _ => {
                for _ in 0..8 + rng.below(8) {
                    s.push(rng.below(256) as u8);
                }
            }
        }
        let k = cat(prefix, &s);
        if !v.contains(&k) {
            v.push(k);
        }
    }
    v.sort();
    v
}

/// The index in [`PREFIX_LENS`] (never the empty prefix) at which a seed
/// forces the first start to be the prefix itself, so that every seed
/// reaches `Reach::short_on_first` by construction; it rotates over the
/// non-empty lengths with the seed.
fn forced_pi(seed: u64) -> usize {
    1 + (seed % (PREFIX_LENS.len() as u64 - 1)) as usize
}

/// The prefix mode at the forced length: the bench shape (`k0…0`), which
/// has keys both below and above it (all `FF` has none above, all `00`
/// none below, random edge bytes may be either); `drawn` elsewhere.
fn forced_mode(forced: bool, drawn: u64) -> u64 {
    if forced { 3 } else { drawn }
}

/// Makes the family's smallest key the prefix itself (it is the prefix or
/// `prefix ‖ 00`; the prefix is below every other key, so `keys` stays
/// sorted and distinct). Draws nothing from the generator.
fn first_is_prefix(keys: &mut [Vec<u8>], prefix: &[u8]) {
    debug_assert!(keys[0] == prefix || keys[0] == tight(prefix));
    keys[0] = prefix.to_vec();
}

/// A descending list of 1 to 8 distinct sequences from `1..=60`.
fn seq_list(rng: &mut SimRng) -> Vec<Seq> {
    let len = [1usize, 1, 2, 3, 5, 8][rng.below(6) as usize];
    let mut q: Vec<Seq> = Vec::with_capacity(len);
    while q.len() < len {
        let x = 1 + rng.below(60);
        if !q.contains(&x) {
            q.push(x);
        }
    }
    q.sort_unstable_by(|a, b| b.cmp(a));
    q
}

/// A plain list over `starts`: each fragment ends at the next start or at
/// its own start `‖ 00`; the last one is unbounded, single-key, ends at
/// `prefix ‖ FF × 8` (inside the prefix) or above the prefix.
fn plain_list(rng: &mut SimRng, prefix: &[u8], starts: &[Vec<u8>]) -> Vec<Frag> {
    let n = starts.len();
    (0..n)
        .map(|i| {
            let s = starts[i].clone();
            let end = if i + 1 < n {
                if rng.chance(1, 2) {
                    Some(starts[i + 1].clone())
                } else {
                    Some(tight(&s))
                }
            } else {
                let ff = cat(prefix, &[0xFF; 8]);
                match rng.below(4) {
                    0 => None,
                    1 => Some(tight(&s)),
                    2 if ff > s => Some(ff),
                    _ => above_prefix(prefix).filter(|e| *e > s),
                }
            };
            Frag {
                start: s,
                end,
                seqs: seq_list(rng),
            }
        })
        .collect()
}

/// The oracle of a plain list: one tombstone per (fragment, sequence).
fn raw_of(frags: &[Frag]) -> Raw {
    Raw::new(
        frags
            .iter()
            .flat_map(|f| {
                f.seqs.iter().map(|&seq| Tomb {
                    start: f.start.clone(),
                    end: f.end.clone(),
                    seq,
                })
            })
            .collect(),
    )
}

/// B1's probes for keys sharing `prefix`: each of its own prefixes (keys
/// shorter than `cp`), the prefix, keys diverging inside it below and
/// above (bare and with a tail), keys diverging right after it, and random
/// keys inside it.
fn prefix_probes(rng: &mut SimRng, prefix: &[u8]) -> Vec<Vec<u8>> {
    let p = prefix.len();
    let mut v: Vec<Vec<u8>> = vec![Vec::new(), vec![0xFF; gens::MAX_KEY], vec![0x00; 3]];
    let cuts: Vec<usize> = if p <= 40 {
        (0..=p).collect()
    } else {
        vec![0, 1, 7, 8, 9, p / 2, p - 2, p - 1, p]
    };
    for &j in &cuts {
        v.push(prefix[..j].to_vec());
        if j < p {
            let b = prefix[j];
            for (d, ok) in [(b.wrapping_sub(1), b > 0), (b.wrapping_add(1), b < 0xFF)] {
                if ok {
                    let mut k = prefix[..j].to_vec();
                    k.push(d);
                    v.push(k.clone());
                    k.extend([0xFF, 0x00, 0x80]);
                    v.push(k);
                }
            }
        }
    }
    for b in [0x00u8, 0x01, 0x7F, 0x80, 0xFE, 0xFF] {
        let k = cat(prefix, &[b]);
        v.push(cat(&k, &[0xFF; 9]));
        v.push(k);
    }
    v.extend(above_prefix(prefix));
    v.extend(below_prefix(prefix));
    for _ in 0..16 {
        let mut k = prefix.to_vec();
        for _ in 0..rng.below(12) {
            k.push([0x00, 0x01, 0x61, 0x80, 0xFE, 0xFF][rng.below(6) as usize]);
        }
        v.push(k);
    }
    v
}

/// The probes around every bound of `frags`: each bound, `‖ 00`, with its
/// last byte one lower, and cut by one byte.
fn bound_probes(frags: &[Frag]) -> Vec<Vec<u8>> {
    let mut v = Vec::new();
    let mut add = |b: &[u8]| {
        v.push(b.to_vec());
        if b.len() < gens::MAX_KEY {
            v.push(tight(b));
        }
        if let Some((&last, rest)) = b.split_last() {
            v.push(rest.to_vec());
            if last > 0 {
                v.push(cat(rest, &[last - 1]));
            }
        }
    };
    for f in frags {
        add(&f.start);
        if let Some(e) = &f.end {
            add(e);
        }
    }
    v
}

fn finish_probes(mut v: Vec<Vec<u8>>) -> Vec<Vec<u8>> {
    v.retain(|k| k.len() <= gens::MAX_KEY);
    v.sort();
    v.dedup();
    v
}

/// Which of B1's cases a probe set reached, over lists (or `MemFrags` top
/// levels) whose starts share a non-empty prefix `pre` (their `cp`). Each
/// counted case is one where a wrong skip gives a wrong answer, so every
/// test asserts it reached all of them: without that, a passing run would
/// say nothing about the prefix skip.
#[derive(Debug, Default)]
struct Reach {
    /// Shorter than `cp`, a prefix of `pre`, and the first start is `pre`
    /// itself (a skip that searched the key's empty rest would land in
    /// the first fragment).
    short_on_first: usize,
    /// Equal to `pre`.
    equal: usize,
    /// Diverging below inside `pre`.
    below: usize,
    /// Diverging above inside `pre`, and covered (the answer comes from
    /// the last fragment, not 0).
    above_covered: usize,
    /// `pre` and more.
    past: usize,
}

impl Reach {
    fn add(&mut self, first_start: &[u8], cp: usize, probes: &[Vec<u8>], raw: &Raw) {
        if cp == 0 {
            return;
        }
        let pre = &first_start[..cp];
        for k in probes {
            let m = k.len().min(cp);
            match k[..m].cmp(&pre[..m]) {
                std::cmp::Ordering::Less => self.below += 1,
                std::cmp::Ordering::Greater => {
                    if raw.cover(k, MAX_SEQ) != 0 {
                        self.above_covered += 1;
                    }
                }
                std::cmp::Ordering::Equal if k.len() < cp => {
                    if first_start.len() == cp {
                        self.short_on_first += 1;
                    }
                }
                std::cmp::Ordering::Equal if k.len() == cp => self.equal += 1,
                std::cmp::Ordering::Equal => self.past += 1,
            }
        }
    }

    #[track_caller]
    fn assert_all(&self, ctx: &str) {
        assert!(
            self.short_on_first > 0
                && self.equal > 0
                && self.below > 0
                && self.above_covered > 0
                && self.past > 0,
            "{ctx}: the probes missed a case of the prefix skip: {self:?}"
        );
    }
}

/// `cover` and `cover_with` at every level against the oracle.
fn sweep_list(ctx: &str, l: &FragList, raw: &Raw, probes: &[Vec<u8>], snaps: &[Seq]) {
    sweep_raw(ctx, raw, probes, snaps, |k, s| l.cover(k, s));
    for kern in levels() {
        sweep_raw(
            &format!("{ctx}, level {}", kern.level()),
            raw,
            probes,
            snaps,
            |k, s| l.cover_with(kern, k, s),
        );
    }
}

/// `MemFrags::cover` and `cover_with` at every level against the oracle.
fn sweep_mem(ctx: &str, m: &MemFrags, raw: &Raw, probes: &[Vec<u8>], snaps: &[Seq]) {
    sweep_raw(ctx, raw, probes, snaps, |k, s| m.cover(k, s));
    for kern in levels() {
        sweep_raw(
            &format!("{ctx}, level {}", kern.level()),
            raw,
            probes,
            snaps,
            |k, s| m.cover_with(kern, k, s),
        );
    }
}

/// B1 through `FragListBuilder`: lists of every size in [`SIZES`] whose
/// starts share exactly a prefix of every length in [`PREFIX_LENS`].
#[test]
fn builder_lists_with_shared_prefixes() {
    for_each_seed(
        "builder_lists_with_shared_prefixes",
        &seeds_or(SEEDS),
        |seed| {
            let mut reach = Reach::default();
            for (pi, &p) in PREFIX_LENS.iter().enumerate() {
                for (ni, &n) in SIZES.iter().enumerate() {
                    let mut rng = SimRng::new(seed << 16 ^ (pi as u64) << 8 ^ ni as u64 ^ 0xB1B1);
                    let mode = rng.below(4);
                    let prefix = prefix_of(&mut rng, p, mode);
                    let starts = family(&mut rng, &prefix, n);
                    let frags = plain_list(&mut rng, &prefix, &starts);
                    let l = build(&frags);
                    let ctx = format!(
                        "prefix {} ({p} bytes, mode {mode}), {} fragments",
                        show(&prefix),
                        l.len()
                    );
                    check_list(&l, &ctx);
                    assert_frags_eq(&ctx, &frags_of(&l), &frags);
                    if l.len() >= 2 {
                        assert_eq!(list_cp(&l), p, "{ctx}: the starts' common prefix");
                    }
                    let raw = raw_of(&frags);
                    let mut probes = prefix_probes(&mut rng, &prefix);
                    probes.extend(bound_probes(&frags));
                    let probes = finish_probes(probes);
                    let snaps = gens::snapshots(&raw.t);
                    sweep_list(&ctx, &l, &raw, &probes, &snaps);
                    if l.len() >= 2 {
                        reach.add(l.start(0), list_cp(&l), &probes, &raw);
                    }
                }
            }
            reach.assert_all("builder lists");
        },
    );
}

/// Tombstones in sequence order whose starts share `prefix`: ranges
/// between keys of `keys`, single-key ranges, and one wide range from a
/// key of `keys` to, by `wide`, the unbounded end, above the prefix, or
/// `FF × 1,024`. All fragment starts then share the prefix.
fn prefix_tombs(
    rng: &mut SimRng,
    prefix: &[u8],
    keys: &[Vec<u8>],
    n: usize,
    wide: u64,
) -> Vec<Tomb> {
    let wide_at = rng.below(n as u64) as usize;
    (0..n)
        .map(|i| {
            let a = rng.below(keys.len() as u64) as usize;
            let start = keys[a].clone();
            let end = if i == wide_at {
                match wide % 3 {
                    0 => None,
                    1 => above_prefix(prefix),
                    _ => Some(vec![0xFF; gens::MAX_KEY]).filter(|e| *e > start),
                }
            } else if a + 1 < keys.len() && rng.chance(2, 3) {
                let b = a + 1 + rng.below((keys.len() - a - 1).min(6) as u64) as usize;
                Some(keys[b].clone())
            } else {
                Some(tight(&start))
            };
            Tomb {
                start,
                end,
                seq: i as Seq + 1,
            }
        })
        .collect()
}

/// B1 through `insert`: lists built tombstone by tombstone over keys that
/// share a prefix of every length in [`PREFIX_LENS`], from 1 to 120
/// tombstones (so both search paths), equal to the oracle's canonical
/// list and answering as the oracle; then the same list through the
/// builder.
#[test]
fn insert_lists_with_shared_prefixes() {
    for_each_seed(
        "insert_lists_with_shared_prefixes",
        &seeds_or(SEEDS),
        |seed| {
            let mut reach = Reach::default();
            for (pi, &p) in PREFIX_LENS.iter().enumerate() {
                let mut rng = SimRng::new(seed << 16 ^ (pi as u64) << 8 ^ 0x1B5E);
                let forced = pi == forced_pi(seed);
                let mode = forced_mode(forced, rng.below(4));
                let prefix = prefix_of(&mut rng, p, mode);
                let count = 2 + rng.below(80) as usize;
                let mut keys = family(&mut rng, &prefix, count);
                if forced {
                    first_is_prefix(&mut keys, &prefix);
                }
                let n = 1 + rng.below(120) as usize;
                let mut tombs = prefix_tombs(&mut rng, &prefix, &keys, n, seed + pi as u64);
                if forced {
                    // The wide range (the one tombstone whose end does not
                    // share the prefix) becomes unbounded: no start leaves
                    // the prefix, and every key above it is covered. Then
                    // the prefix and the family's largest key as single-key
                    // ranges: the first fragment starts at the prefix (no
                    // start is below it) and another at the largest key, so
                    // the list's `cp` is the prefix and its first start
                    // equals it.
                    for t in &mut tombs {
                        if !matches!(&t.end, Some(e) if e.starts_with(&prefix)) {
                            t.end = None;
                        }
                    }
                    let hi = keys[keys.len() - 1].clone();
                    for s in [prefix.clone(), hi] {
                        tombs.push(Tomb {
                            end: Some(tight(&s)),
                            start: s,
                            seq: tombs.len() as Seq + 1,
                        });
                    }
                }
                let n = tombs.len();
                let raw = Raw::new(tombs.clone());
                let flat = build_by_insert(&tombs);
                let ctx = format!(
                    "prefix {} ({p} bytes, mode {mode}), {n} tombstones, {} fragments, cp {}",
                    show(&prefix),
                    flat.len(),
                    list_cp(&flat)
                );
                check_list(&flat, &ctx);
                assert_frags_eq(&ctx, &frags_of(&flat), &raw.fragments());
                assert!(list_cp(&flat) >= p, "{ctx}: every start shares the prefix");
                let mut probes = prefix_probes(&mut rng, &prefix);
                probes.extend(bound_probes(&frags_of(&flat)));
                let probes = finish_probes(probes);
                let snaps = gens::snapshots(&tombs);
                sweep_list(&ctx, &flat, &raw, &probes, &snaps);
                let built = build(&frags_of(&flat));
                sweep_raw(&format!("{ctx}, builder"), &raw, &probes, &snaps, |k, s| {
                    built.cover(k, s)
                });
                if flat.len() >= 2 {
                    reach.add(flat.start(0), list_cp(&flat), &probes, &raw);
                }
                if forced {
                    assert!(
                        flat.len() >= 2
                            && flat.start(0) == prefix.as_slice()
                            && list_cp(&flat) == p,
                        "{ctx}: the forced list starts at the prefix, its cp"
                    );
                    let mut own = Reach::default();
                    own.add(flat.start(0), p, &probes, &raw);
                    own.assert_all(&format!("{ctx}, the forced list"));
                }
            }
            reach.assert_all("insert lists");
        },
    );
}

/// The fixed case: starts that are prefixes of other starts (`ab`, `abc…`,
/// `abz`), keys shorter than the prefix, equal to it, and diverging inside
/// it both ways.
#[test]
fn prefix_divergence() {
    named::prefix_divergence();
}

/// Fixed lists with the empty start: `["", x)` with starts sharing nothing
/// (`cp` 0), and a single fragment `[s, e)` (its `cp` is all of `s`) and
/// `[s, ∞)`, probed at keys shorter than, equal to, and diverging from `s`.
#[test]
fn empty_start_and_single_fragment() {
    let snaps: Vec<Seq> = vec![0, 1, 2, 3, 4, MAX_SEQ];
    let lists: Vec<Vec<Frag>> = vec![
        vec![Frag {
            start: Vec::new(),
            end: Some(b"\x00".to_vec()),
            seqs: vec![3, 1],
        }],
        vec![
            Frag {
                start: Vec::new(),
                end: Some(b"ab".to_vec()),
                seqs: vec![2],
            },
            Frag {
                start: b"abc".to_vec(),
                end: None,
                seqs: vec![4, 3],
            },
        ],
        vec![Frag {
            start: b"k0000000".to_vec(),
            end: Some(b"k0000000\x00".to_vec()),
            seqs: vec![1],
        }],
        vec![Frag {
            start: vec![0x80; 17],
            end: None,
            seqs: vec![2],
        }],
        vec![Frag {
            start: vec![0xFF; gens::MAX_KEY],
            end: None,
            seqs: vec![4, 2, 1],
        }],
    ];
    let mut rng = SimRng::new(0xE5);
    for frags in &lists {
        let l = build(frags);
        let ctx = format!("{frags:?}");
        check_list(&l, &ctx);
        let raw = raw_of(frags);
        let mut probes = bound_probes(frags);
        probes.extend(prefix_probes(&mut rng, &frags[0].start));
        probes.extend(prefix_probes(&mut rng, &frags[frags.len() - 1].start));
        let probes = finish_probes(probes);
        sweep_list(&ctx, &l, &raw, &probes, &snaps);
        let tombs: Vec<Tomb> = {
            let mut t = raw.t.clone();
            t.sort_by_key(|t| t.seq);
            t
        };
        // The same tombstones through `insert` and `MemFrags` (unique
        // sequences only).
        let mut seqs: Vec<Seq> = tombs.iter().map(|t| t.seq).collect();
        seqs.dedup();
        if seqs.len() == tombs.len() {
            let flat = build_by_insert(&tombs);
            sweep_list(&format!("{ctx}, insert"), &flat, &raw, &probes, &snaps);
            let m = rdel_util::mem_by_insert(&tombs);
            sweep_mem(&format!("{ctx}, MemFrags"), &m, &raw, &probes, &snaps);
        }
    }
}

/// One step of the `MemFrags` scenario: the tombstones and what it does
/// to the top level's prefix.
struct Phase {
    name: &'static str,
    tombs: Vec<(Vec<u8>, Option<Vec<u8>>)>,
}

/// The phases over `keys` (sharing `prefix`): one leaf; many leaves
/// inside the prefix; an unbounded tail from its last key; a range
/// diverging below inside it; ranges above it (enough to open a new last
/// leaf); a range with another first byte; a wide range.
fn phases(rng: &mut SimRng, prefix: &[u8], keys: &[Vec<u8>]) -> Vec<Phase> {
    let mut out = Vec::new();
    out.push(Phase {
        name: "one leaf",
        tombs: keys
            .iter()
            .take(4)
            .map(|k| (k.clone(), Some(tight(k))))
            .collect(),
    });
    let mut inside: Vec<(Vec<u8>, Option<Vec<u8>>)> = Vec::new();
    for _ in 0..60 {
        let a = 4 + rng.below(keys.len() as u64 - 4) as usize;
        let end = if a + 1 < keys.len() && rng.chance(1, 2) {
            Some(keys[a + 1].clone())
        } else {
            Some(tight(&keys[a]))
        };
        inside.push((keys[a].clone(), end));
    }
    out.push(Phase {
        name: "inside the prefix",
        tombs: inside,
    });
    // From the family's last key to the unbounded end: the top prefix
    // stays, and keys diverging above it are covered.
    if let Some(last) = keys.last() {
        out.push(Phase {
            name: "unbounded tail",
            tombs: vec![(last.clone(), None)],
        });
    }
    if let Some(b) = below_prefix(prefix) {
        out.push(Phase {
            name: "below, inside the prefix",
            tombs: vec![(b.clone(), Some(tight(&b)))],
        });
    }
    if let Some(a) = above_prefix(prefix) {
        out.push(Phase {
            name: "above the prefix",
            tombs: (0..40u8)
                .map(|i| {
                    let s = cat(&a, &[i, 0x01]);
                    (s.clone(), Some(tight(&s)))
                })
                .collect(),
        });
    }
    let other: (Vec<u8>, Option<Vec<u8>>) = match (prefix.first(), rng.below(2)) {
        (Some(&f), 0) if f > 0 => (vec![f - 1], Some(vec![f - 1, 0x00])),
        _ => (Vec::new(), Some(vec![0x00, 0x00])),
    };
    out.push(Phase {
        name: "another first byte",
        tombs: vec![other],
    });
    out.push(Phase {
        name: "wide",
        tombs: vec![(prefix.to_vec(), None)],
    });
    out
}

/// B1 at `MemFrags`'s top level. After every insert: the new value answers
/// as the oracle (at the probes of the shared prefix, of the top level's
/// current prefix, and around the new range), at every level; the
/// previous value answers as its own oracle; one leaf, the top prefix
/// staying, and shrinking (to 0 in the end) all happen. At the end every
/// value kept along the way answers as its oracle.
#[test]
fn memfrags_top_prefix_stays_and_shrinks() {
    for_each_seed(
        "memfrags_top_prefix_stays_and_shrinks",
        &seeds_or(SEEDS),
        |seed| {
            let mut reach = Reach::default();
            for (pi, &p) in PREFIX_LENS.iter().enumerate() {
                let mut rng = SimRng::new(seed << 16 ^ (pi as u64) << 8 ^ 0x3E3B1);
                let forced = pi == forced_pi(seed);
                let mode = forced_mode(forced, rng.below(4));
                let prefix = prefix_of(&mut rng, p, mode);
                let mut keys = family(&mut rng, &prefix, 60);
                // The "one leaf" phase inserts the family's first key first
                // and nothing goes below it until the range below the
                // prefix, so with that key the prefix itself the first leaf
                // starts at the prefix (the top `cp`) while the scenario
                // asserts two or more leaves inside it; the unbounded tail
                // then covers every key above it.
                if forced {
                    first_is_prefix(&mut keys, &prefix);
                }
                let base_probes = prefix_probes(&mut rng, &prefix);
                let mut m = MemFrags::new();
                let mut tombs: Vec<Tomb> = Vec::new();
                let mut kept: Vec<(MemFrags, usize)> = Vec::new();
                let mut cps: Vec<(&'static str, usize, usize)> = Vec::new();
                // The cases the forced length reaches on its own.
                let mut own = Reach::default();
                for phase in phases(&mut rng, &prefix, &keys) {
                    for (s, e) in phase.tombs {
                        let seq = tombs.len() as Seq + 1;
                        let t = Tomb {
                            start: s,
                            end: e,
                            seq,
                        };
                        let ctx = format!(
                            "prefix {} ({p} bytes, mode {mode}), {}: insert {seq} {t:?}",
                            show(&prefix),
                            phase.name
                        );
                        let next = m
                            .insert(&t.start, t.end.as_deref(), t.seq)
                            .unwrap_or_else(|err| panic!("{ctx}: refused: {err:?}"));
                        tombs.push(t);
                        let raw = Raw::new(tombs.clone());
                        let cp = top_cp(&next);
                        let ctx = format!("{ctx} ({} leaves, top cp {cp})", next.leaves().len());
                        let mut probes = base_probes.clone();
                        if let Some(l0) = next.leaves().first() {
                            let top = &l0.start(0)[..cp];
                            if top != prefix.as_slice() {
                                probes.extend(prefix_probes(&mut rng, top));
                            }
                        }
                        let last = &tombs[tombs.len() - 1];
                        probes.extend(gens::near(&keys, &last.start));
                        if let Some(e) = &last.end {
                            probes.extend(gens::near(&keys, e));
                        }
                        for leaf in next.leaves() {
                            probes.push(leaf.start(0).to_vec());
                        }
                        let probes = finish_probes(probes);
                        let mut snaps: Vec<Seq> = vec![0, 1, seq / 2, MAX_SEQ];
                        snaps.extend(seq.saturating_sub(3)..=seq + 1);
                        snaps.push(1 + rng.below(seq));
                        sweep_mem(&ctx, &next, &raw, &probes, &snaps);
                        if next.leaves().len() >= 2 {
                            reach.add(next.leaves()[0].start(0), cp, &probes, &raw);
                            if forced {
                                own.add(next.leaves()[0].start(0), cp, &probes, &raw);
                            }
                        }
                        // The previous value, unchanged.
                        let prev_raw = Raw::new(tombs[..tombs.len() - 1].to_vec());
                        sweep_raw(
                            &format!("{ctx}: the previous value"),
                            &prev_raw,
                            &probes,
                            &snaps,
                            |k, s| m.cover(k, s),
                        );
                        cps.push((phase.name, next.leaves().len(), cp));
                        let prev = std::mem::replace(&mut m, next);
                        if rng.chance(1, 4) {
                            kept.push((prev, tombs.len() - 1));
                        }
                    }
                }
                let ctx = format!("prefix {} ({p} bytes, mode {mode})", show(&prefix));
                // The scenario reached each case B1 names.
                assert!(
                    cps.iter().any(|&(_, leaves, _)| leaves == 1),
                    "{ctx}: never one leaf ({cps:?})"
                );
                let inside: Vec<usize> = cps
                    .iter()
                    .filter(|c| (c.0 == "inside the prefix" || c.0 == "unbounded tail") && c.1 >= 2)
                    .map(|c| c.2)
                    .collect();
                assert!(
                    !inside.is_empty() && inside.iter().all(|&c| c >= p),
                    "{ctx}: the top prefix inside it ({cps:?})"
                );
                if forced {
                    own.assert_all(&format!("{ctx}, the forced length ({cps:?})"));
                }
                // A range diverging below inside the prefix shrinks the top
                // prefix to where it diverges.
                if let Some(j) = prefix.iter().rposition(|&b| b > 0) {
                    let below = cps.iter().find(|c| c.0 == "below, inside the prefix");
                    assert_eq!(
                        below.map(|c| c.2),
                        Some(j),
                        "{ctx}: the top prefix after a range below ({cps:?})"
                    );
                }
                assert_eq!(
                    cps.last().map(|c| c.2),
                    Some(0),
                    "{ctx}: the top prefix ends at 0 ({cps:?})"
                );
                // Every value kept answers as its oracle.
                let mut probes = base_probes.clone();
                probes.extend(bound_probes(&frags_of(&m.to_list().expect("to_list"))));
                let probes = finish_probes(probes);
                for (v, count) in &kept {
                    let c = *count as Seq;
                    let snaps: Vec<Seq> = vec![0, 1, c / 2, c.saturating_sub(1), c, c + 1, MAX_SEQ];
                    let raw = Raw::new(tombs[..*count].to_vec());
                    sweep_mem(
                        &format!("{ctx}: the value after {count} inserts, at the end"),
                        v,
                        &raw,
                        &probes,
                        &snaps,
                    );
                }
            }
            reach.assert_all("MemFrags top level");
        },
    );
}
