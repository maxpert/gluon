//! Slice 049b (`the design notes`): shared
//! helpers for `tests/rdel_*.rs`. Later slices (049a, 049d) use them
//! read-only.
//!
//! - [`oracle`]: `Raw`, the brute-force tombstone set, and its canonical
//!   fragment list.
//! - [`gens`]: the seeded generators of keys, tombstones, probes and
//!   snapshots.
//! - [`named`]: the fixed cases of §4.1 and §4.3 that the canaries reuse.
//!
//! **Seeds:** `GLUON_RDEL_SEEDS` sets the count (default 50);
//! `GLUON_RDEL_SEED=n` replays one. Every failure names its seed, the
//! function, the key and the snapshot.
//!
//! # The interface under test (this red commit)
//!
//! `gluon_storage::range_del::{FragList, FragListBuilder, FragError,
//! MemFrags, insert, merge, prune, clip, canonical, LEAF_FRAGMENTS,
//! FENCE_ABOVE, FIRST_LE_ABOVE}`, as in the slice's §2, with review 1's
//! changes: `merged_totals(&[&FragList]) -> Totals`, `merge(lists,
//! limit_bytes) -> Result<FragList, FragError>` and `MemFrags::to_list()
//! -> Result<FragList, FragError>`.

#![allow(dead_code)]

// `gen` is a reserved word in edition 2024.
#[path = "gen.rs"]
pub mod gens;
pub mod named;
pub mod oracle;

use gluon_storage::key::MAX_SEQ;
use gluon_storage::range_del::{FragList, FragListBuilder, MemFrags, Seq};

use oracle::{Frag, Raw, Tomb, contains, frags_cover, show};

/// The seeds to run: `GLUON_RDEL_SEED=n` alone, else `0..GLUON_RDEL_SEEDS`
/// (default `default` in release builds; a fifth of it, at least 1, in
/// debug builds, so the debug runs of §7 stay within `scripts/heavy`'s
/// timeout).
pub fn seeds_or(default: u64) -> Vec<u64> {
    if let Ok(s) = std::env::var("GLUON_RDEL_SEED") {
        let s: u64 = s.trim().parse().expect("GLUON_RDEL_SEED must be a u64");
        return vec![s];
    }
    let default = if cfg!(debug_assertions) {
        (default / 5).max(1)
    } else {
        default
    };
    let n = std::env::var("GLUON_RDEL_SEEDS")
        .ok()
        .map(|v| v.trim().parse().expect("GLUON_RDEL_SEEDS must be a u64"))
        .unwrap_or(default);
    (0..n).collect()
}

/// The seeds of §4: default 50 (10 in debug builds).
pub fn seeds() -> Vec<u64> {
    seeds_or(50)
}

/// Runs `f` for every seed; a failure names its seed and how to replay it.
pub fn for_each_seed(name: &str, seeds: &[u64], f: impl Fn(u64)) {
    for &seed in seeds {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(seed)));
        if let Err(e) = r {
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| e.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_default();
            panic!("{name}: seed {seed} failed (replay: GLUON_RDEL_SEED={seed}): {msg}");
        }
    }
}

/// The list as plain data, through the public accessors.
pub fn frags_of(l: &FragList) -> Vec<Frag> {
    (0..l.len())
        .map(|i| Frag {
            start: l.start(i).to_vec(),
            end: l.end(i).map(<[u8]>::to_vec),
            seqs: l.seqs(i).to_vec(),
        })
        .collect()
}

/// Length of the common prefix of `a` and `b`.
pub fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The common prefix length of a list's starts (that of its first and
/// last start, as they are sorted): `cp` of §5 bench ruling B1. 0 when
/// empty.
pub fn list_cp(l: &FragList) -> usize {
    match l.len() {
        0 => 0,
        n => common_prefix(l.start(0), l.start(n - 1)),
    }
}

/// Totals of a plain list: (fragments, seqs, key bytes).
pub fn totals(frags: &[Frag]) -> (usize, usize, usize) {
    let seqs = frags.iter().map(|f| f.seqs.len()).sum();
    let kb = frags
        .iter()
        .map(|f| f.start.len() + f.end.as_ref().map_or(0, Vec::len))
        .sum();
    (frags.len(), seqs, kb)
}

/// A list built by `FragListBuilder::with_capacity` with exact totals.
pub fn build(frags: &[Frag]) -> FragList {
    let (n, s, kb) = totals(frags);
    let mut b = FragListBuilder::with_capacity(n, s, kb);
    for (i, f) in frags.iter().enumerate() {
        b.push(&f.start, f.end.as_deref(), &f.seqs)
            .unwrap_or_else(|e| panic!("build: push of fragment {i} {f:?} refused: {e:?}"));
    }
    b.finish()
}

/// The list built by `range_del::insert` from empty, tombstone by
/// tombstone (in the given order, which must be sequence order).
pub fn build_by_insert(tombs: &[Tomb]) -> FragList {
    let mut l = FragList::empty();
    for t in tombs {
        l = gluon_storage::range_del::insert(&l, &t.start, t.end.as_deref(), t.seq)
            .unwrap_or_else(|e| panic!("insert of {t:?} refused: {e:?}"));
    }
    l
}

/// The `MemFrags` built by `MemFrags::insert` from empty.
pub fn mem_by_insert(tombs: &[Tomb]) -> MemFrags {
    let mut m = MemFrags::new();
    for t in tombs {
        m = m
            .insert(&t.start, t.end.as_deref(), t.seq)
            .unwrap_or_else(|e| panic!("MemFrags::insert of {t:?} refused: {e:?}"));
    }
    m
}

/// Structural invariants of §4.1 that the public API shows (the column
/// invariants, `heads`, `newest` and the fence, are checked by the unit
/// tests in `range_del/tests.rs`):
///
/// - sorted and non-overlapping (`end[i] <= start[i+1]`);
/// - `start < end` when bounded; only the last fragment unbounded;
/// - keys at most 1,024 bytes;
/// - lists non-empty, strictly descending, each sequence in `1..=MAX_SEQ`;
/// - `min_seq` and `max_seq` exact (0 when empty); `seq_count` and
///   `key_bytes` exact; `is_empty` agrees with `len`; `is_canonical`
///   agrees with a scan for touching equal lists;
/// - `locate` agrees with a brute-force scan at every fragment edge.
pub fn check_list(l: &FragList, ctx: &str) {
    let n = l.len();
    assert_eq!(l.is_empty(), n == 0, "{ctx}: is_empty vs len {n}");
    let frags = frags_of(l);
    for (i, f) in frags.iter().enumerate() {
        assert!(
            f.start.len() <= gens::MAX_KEY,
            "{ctx}: fragment {i} start too long"
        );
        match &f.end {
            Some(e) => {
                assert!(e.len() <= gens::MAX_KEY, "{ctx}: fragment {i} end too long");
                assert!(f.start < *e, "{ctx}: fragment {i} {f:?}: start >= end");
            }
            None => assert_eq!(i + 1, n, "{ctx}: fragment {i} {f:?} unbounded, not last"),
        }
        if let Some(next) = frags.get(i + 1) {
            let e = f.end.as_ref().expect("checked above");
            assert!(
                *e <= next.start,
                "{ctx}: fragments {i} {f:?} and {} {next:?} overlap or are unsorted",
                i + 1
            );
        }
        assert!(
            !f.seqs.is_empty(),
            "{ctx}: fragment {i} {f:?} has no sequence"
        );
        assert!(
            f.seqs.windows(2).all(|w| w[0] > w[1]),
            "{ctx}: fragment {i} {f:?}: list not strictly descending"
        );
        assert!(
            f.seqs.iter().all(|&s| (1..=MAX_SEQ).contains(&s)),
            "{ctx}: fragment {i} {f:?}: a sequence outside 1..=MAX_SEQ"
        );
    }
    let all = frags.iter().flat_map(|f| f.seqs.iter().copied());
    assert_eq!(
        l.min_seq(),
        all.clone().min().unwrap_or(0),
        "{ctx}: min_seq"
    );
    assert_eq!(l.max_seq(), all.max().unwrap_or(0), "{ctx}: max_seq");
    assert_eq!(l.is_canonical(), is_canon(&frags), "{ctx}: is_canonical");
    let (_, s, kb) = totals(&frags);
    assert_eq!(l.seq_count(), s as u64, "{ctx}: seq_count");
    assert_eq!(l.key_bytes(), kb as u64, "{ctx}: key_bytes");
    let mut edges: Vec<Vec<u8>> = vec![Vec::new(), vec![0xFF; gens::MAX_KEY]];
    for f in &frags {
        edges.extend(gens::near(&[], &f.start));
        if let Some(e) = &f.end {
            edges.extend(gens::near(&[], e));
        }
    }
    for k in &edges {
        assert_eq!(
            l.locate(k),
            locate_brute(&frags, k),
            "{ctx}: locate({})",
            show(k)
        );
    }
}

/// `locate` by brute force: `Ok(i)` when fragment `i` holds `k`, else
/// `Err(i)` with `i` the first fragment whose start is above `k`.
pub fn locate_brute(frags: &[Frag], k: &[u8]) -> Result<usize, usize> {
    let i = frags.iter().take_while(|f| f.start.as_slice() <= k).count();
    if i > 0 && contains(&frags[i - 1].start, frags[i - 1].end.as_deref(), k) {
        Ok(i - 1)
    } else {
        Err(i)
    }
}

/// Whether a plain list is canonical: no two touching fragments with
/// equal lists.
pub fn is_canon(frags: &[Frag]) -> bool {
    frags
        .windows(2)
        .all(|w| !(w[0].end.as_deref() == Some(w[1].start.as_slice()) && w[0].seqs == w[1].seqs))
}

/// Checks `cover(k, S)` against `want(k, S)` for every probe and every
/// snapshot, through `got`.
pub fn sweep(
    ctx: &str,
    probes: &[Vec<u8>],
    snaps: &[Seq],
    got: impl Fn(&[u8], Seq) -> Seq,
    want: impl Fn(&[u8], Seq) -> Seq,
) {
    for k in probes {
        for &s in snaps {
            let (g, w) = (got(k, s), want(k, s));
            assert_eq!(
                g,
                w,
                "{ctx}: cover(key {}, snapshot {s}) = {g}, oracle {w}",
                show(k)
            );
        }
    }
}

/// `sweep` against the oracle, which answers each probe from its
/// descending covering list (one scan per probe, not per snapshot).
pub fn sweep_raw(
    ctx: &str,
    raw: &Raw,
    probes: &[Vec<u8>],
    snaps: &[Seq],
    got: impl Fn(&[u8], Seq) -> Seq,
) {
    for k in probes {
        let cov = raw.covering(k);
        for &s in snaps {
            let w = cov.iter().copied().find(|&q| q <= s).unwrap_or(0);
            let g = got(k, s);
            assert_eq!(
                g,
                w,
                "{ctx}: cover(key {}, snapshot {s}) = {g}, oracle {w}",
                show(k)
            );
        }
    }
}

/// `sweep` against a plain fragment list.
pub fn sweep_frags(
    ctx: &str,
    frags: &[Frag],
    probes: &[Vec<u8>],
    snaps: &[Seq],
    got: impl Fn(&[u8], Seq) -> Seq,
) {
    sweep(ctx, probes, snaps, got, |k, s| frags_cover(frags, k, s));
}

/// The probes around one tombstone's edges (every snapshot is checked at
/// them after each insert).
pub fn probes_near(pool: &[Vec<u8>], t: &Tomb) -> Vec<Vec<u8>> {
    let mut v = gens::near(pool, &t.start);
    if let Some(e) = &t.end {
        v.extend(gens::near(pool, e));
    }
    v
}

/// Asserts two plain lists are equal, naming the first difference.
#[track_caller]
pub fn assert_frags_eq(ctx: &str, got: &[Frag], want: &[Frag]) {
    if got == want {
        return;
    }
    let i = got
        .iter()
        .zip(want)
        .position(|(a, b)| a != b)
        .unwrap_or(got.len().min(want.len()));
    panic!(
        "{ctx}: lists differ at fragment {i}: got {:?}, want {:?} (lengths {} and {})",
        got.get(i),
        want.get(i),
        got.len(),
        want.len()
    );
}

/// Review 1, M1: the merge blow-up. List `a` is one fragment `[a, z)` with
/// the `nested` sequences `nested..=1`; list `b` is `singles` single-key
/// fragments `[m{i:06}, m{i:06} ‖ 0x00)` inside it, at sequences
/// `nested + 1 + i`. Their merge holds about `2 × nested × singles`
/// sequences (see [`blowup_totals`]).
pub fn blowup(nested: u64, singles: u64) -> (FragList, FragList) {
    let seqs: Vec<Seq> = (1..=nested).rev().collect();
    let mut a = FragListBuilder::with_capacity(1, seqs.len(), 2);
    a.push(b"a", Some(b"z"), &seqs).expect("blowup: push a");
    let mut b =
        FragListBuilder::with_capacity(singles as usize, singles as usize, 15 * singles as usize);
    for i in 0..singles {
        let k = format!("m{i:06}").into_bytes();
        let mut e = k.clone();
        e.push(0);
        b.push(&k, Some(&e), &[nested + 1 + i])
            .expect("blowup: push b");
    }
    (a.finish(), b.finish())
}

/// The merged totals of `blowup(nested, singles)` for `singles >= 1`, as
/// (fragments, sequences, key bytes). The bounds are `a`, then `m_i` and
/// `m_i ‖ 0x00` for each single, then `z`; every piece between two of them
/// is inside `[a, z)`:
///
/// - `[a, m_0)`: `nested` sequences, 1 + 7 key bytes;
/// - `[m_i, m_i ‖ 0x00)`, `singles` of them: `nested + 1` sequences,
///   7 + 8 key bytes;
/// - `[m_i ‖ 0x00, m_(i+1))`, `singles - 1` of them: `nested` sequences,
///   8 + 7 key bytes;
/// - `[m_last ‖ 0x00, z)`: `nested` sequences, 8 + 1 key bytes.
pub fn blowup_totals(nested: u64, singles: u64) -> (u64, u64, u64) {
    let frags = 2 * singles + 1;
    let seqs = nested + singles * (nested + 1) + (singles - 1) * nested + nested;
    let key_bytes = 8 + 15 * singles + 15 * (singles - 1) + 9;
    (frags, seqs, key_bytes)
}
