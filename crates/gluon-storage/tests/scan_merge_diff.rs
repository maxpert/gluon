//! Slice 019 (`the design notes`), acceptance 1 and 3:
//! the scan merge against a copy of the `MergingIter`/`scan` it replaces,
//! at every SIMD level this CPU has.
//!
//! - **Oracle.** `OracleMerge` and `oracle_scan` below are a copy of
//!   `iter::MergingIter` and `iter::scan` as of `76f9e82`: a linear pass
//!   over the heads with `cmp_internal`, the earlier source winning a tie,
//!   and the per-user-key `done` filter. They run over the entries the test
//!   put into each source, so they do not depend on the cursor API the
//!   slice changes. A naive `BTreeMap` model checks the oracle itself.
//! - **Under test.** `gluon_storage::testing::scan_sources`, the slice's
//!   hook: the engine's scan over explicit sources (memtables, L0 tables
//!   and levels of non-overlapping tables), with the merge's comparisons
//!   made through a chosen `Kernels`. The tables are opened with the same
//!   kernels (`Table::open_with_kernels`).
//! - **Inputs.** Random multi-source stores: 0-3 memtables (sometimes an
//!   empty one, as `Db` always has), 0-3 L0 tables, 0-2 levels of 1-4
//!   tables; overlapping keys with many versions and tombstones; block
//!   sizes from one entry per block to 4 KiB. Keys mix edge keys (the
//!   empty key, `\0` runs, keys tying on their 8-byte prefix with and
//!   without zero padding, `FF` runs, long keys sharing a prefix) with
//!   random keys over a small alphabet, so prefix ties are common.
//! - **Seqs.** Half the seeds give newer sources higher seqs, as a real
//!   store does; the other half spread seqs at random over the sources.
//!   The merge order is `cmp_internal`, which does not depend on which
//!   source holds an entry, so both are valid inputs, and only the second
//!   catches a merge that breaks a tie on equal user keys by source order
//!   instead of by seq.
//! - **Scans.** For each seed and SIMD level: a full scan at every
//!   snapshot that changes visibility (0, every seq, `MAX_SEQ`), a random
//!   bounded scan at each of those snapshots, and extra scans with `start`
//!   and `end` at, just below and just above stored keys, `end <= start`,
//!   and limits 0, 1, 2, 3, random and unbounded.
//! - **Db.** A seeded differential of `Db::scan`/`Db::scan_at` against the
//!   naive model, with flushes and compactions, so the engine's own wiring
//!   of sources is covered too. It runs at the process's SIMD level (set
//!   `GLUON_SIMD` to force one).
//! - **Errors.** A flipped byte anywhere in a data block of a table, a
//!   single table or one inside a level, makes a full scan an `Err`, never
//!   a panic or a wrong `Ok`.
//!
//! Seeds: `GLUON_SCAN_SEEDS=n` sets every seeded test's count;
//! `GLUON_SCAN_SEED=n` replays one seed. A failure names its seed and the
//! SIMD level.
//!
//! No golden-bytes or crash tests: the slice changes no persisted format
//! and no durability path.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::env;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;

use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::{Kind, MAX_SEQ, Seq, cmp_internal};
use gluon_storage::memtable::Memtable;
use gluon_storage::testing::{
    ScanSource, Table, TableBuilder, TableMeta, TableOptions, scan_sources, table_path,
};
use gluon_storage::{Db, Options, Snapshot};

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;
/// Scan arguments: `(start, end, limit)`.
type Case<'a> = (&'a [u8], Option<&'a [u8]>, usize);

// ---------------------------------------------------------------------------
// Seeds and failure reporting
// ---------------------------------------------------------------------------

fn seeds(default: u64) -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_SCAN_SEED") {
        return vec![s.trim().parse().expect("GLUON_SCAN_SEED must be a u64")];
    }
    let n: u64 = env::var("GLUON_SCAN_SEEDS")
        .map(|s| s.trim().parse().expect("GLUON_SCAN_SEEDS must be a u64"))
        .unwrap_or(default);
    (0..n).collect()
}

fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    e.downcast_ref::<String>()
        .cloned()
        .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_else(|| "non-string panic".to_string())
}

/// Runs `f` for each seed; a panic is re-raised naming the seed.
fn for_each_seed(test: &str, default: u64, f: impl Fn(u64)) {
    for seed in seeds(default) {
        if let Err(e) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            panic!(
                "{test}: seed {seed} failed (replay with GLUON_SCAN_SEED={seed}): {}",
                panic_text(&*e)
            );
        }
    }
}

/// Every SIMD level this CPU runs, scalar first.
fn levels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).expect("available level"))
        .collect()
}

fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{:02x?}..({} bytes)", &k[..16], k.len())
    } else {
        format!("{k:02x?}")
    }
}

fn show_pairs(p: &Pairs) -> String {
    let v: Vec<String> = p
        .iter()
        .take(12)
        .map(|(k, v)| format!("{}={}", show(k), show(v)))
        .collect();
    format!(
        "{} pairs [{}{}]",
        p.len(),
        v.join(", "),
        if p.len() > 12 { ", .." } else { "" }
    )
}

// ---------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------

/// One version as the test wrote it.
#[derive(Debug, Clone, PartialEq, Eq)]
struct E {
    key: Vec<u8>,
    seq: Seq,
    kind: Kind,
    value: Vec<u8>,
}

fn sort_internal(v: &mut [E]) {
    v.sort_by(|a, b| cmp_internal(&a.key, a.seq, &b.key, b.seq));
}

/// One source's contents, in internal order.
#[derive(Debug, Clone)]
enum Spec {
    Mem(Vec<E>),
    /// One table and its block size.
    Table(Vec<E>, usize),
    /// Tables of one level, sorted by key, with disjoint user-key ranges.
    Level(Vec<(Vec<E>, usize)>),
}

impl Spec {
    /// Every entry of the source in internal order (a level's tables
    /// concatenated).
    fn entries(&self) -> Vec<E> {
        match self {
            Spec::Mem(v) | Spec::Table(v, _) => v.clone(),
            Spec::Level(ts) => ts.iter().flat_map(|(v, _)| v.iter().cloned()).collect(),
        }
    }
}

/// The sources built from specs: memtables filled, tables written to a
/// `SimFs` and opened with one SIMD level's kernels.
enum Built {
    Mem(Arc<Memtable>),
    Table(TableMeta, Arc<Table>),
    Level(Vec<(TableMeta, Arc<Table>)>),
}

struct Store {
    built: Vec<Built>,
}

impl Store {
    fn sources(&self) -> Vec<ScanSource> {
        self.built
            .iter()
            .map(|b| match b {
                Built::Mem(m) => ScanSource::Mem(Arc::clone(m)),
                Built::Table(_, t) => ScanSource::Table(Arc::clone(t)),
                Built::Level(ts) => {
                    ScanSource::Level(ts.iter().map(|(m, t)| (m.clone(), Arc::clone(t))).collect())
                }
            })
            .collect()
    }

    /// The same sources with every table reopened from `fs` (the memtables
    /// are shared).
    fn reopen(&self, fs: &Arc<dyn Fs>, kernels: &'static Kernels) -> Store {
        let open = |m: &TableMeta| {
            let p = table_path(Path::new(DIR), m.number);
            (
                m.clone(),
                Table::open_with_kernels(fs, &p, m.number, kernels).unwrap(),
            )
        };
        let built = self
            .built
            .iter()
            .map(|b| match b {
                Built::Mem(m) => Built::Mem(Arc::clone(m)),
                Built::Table(m, _) => {
                    let (m, t) = open(m);
                    Built::Table(m, t)
                }
                Built::Level(ts) => Built::Level(ts.iter().map(|(m, _)| open(m)).collect()),
            })
            .collect();
        Store { built }
    }
}

const DIR: &str = "db";

fn new_fs() -> Arc<dyn Fs> {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new(DIR)).unwrap();
    fs
}

fn write_table(
    fs: &Arc<dyn Fs>,
    number: u64,
    entries: &[E],
    block_bytes: usize,
    kernels: &'static Kernels,
) -> (TableMeta, Arc<Table>) {
    assert!(!entries.is_empty(), "a table holds at least one entry");
    let path = table_path(Path::new(DIR), number);
    let opts = TableOptions {
        block_bytes,
        ..TableOptions::default()
    };
    let mut b = TableBuilder::new(fs, &path, number, opts).unwrap();
    for e in entries {
        b.add(&e.key, e.seq, e.kind, &e.value).unwrap();
    }
    let meta = b.finish().unwrap();
    let t = Table::open_with_kernels(fs, &path, number, kernels).unwrap();
    (meta, t)
}

fn build(specs: &[Spec], kernels: &'static Kernels) -> (Arc<dyn Fs>, Store) {
    let fs = new_fs();
    let mut number = 1u64;
    let mut built = Vec::new();
    for s in specs {
        built.push(match s {
            Spec::Mem(v) => {
                let m = Arc::new(Memtable::new());
                for e in v {
                    m.insert(&e.key, e.seq, e.kind, &e.value);
                }
                Built::Mem(m)
            }
            Spec::Table(v, bb) => {
                number += 1;
                let (m, t) = write_table(&fs, number, v, *bb, kernels);
                Built::Table(m, t)
            }
            Spec::Level(ts) => Built::Level(
                ts.iter()
                    .map(|(v, bb)| {
                        number += 1;
                        write_table(&fs, number, v, *bb, kernels)
                    })
                    .collect(),
            ),
        });
    }
    (fs, Store { built })
}

// ---------------------------------------------------------------------------
// The oracle: a copy of `iter::MergingIter` and `iter::scan` at 76f9e82
// ---------------------------------------------------------------------------

/// One source of the oracle: its entries in internal order and a cursor.
struct OracleSource {
    entries: Vec<E>,
    pos: usize,
}

impl OracleSource {
    /// So that `next` returns the first entry whose user key is `>= key`.
    fn seek(&mut self, key: &[u8]) {
        self.pos = self.entries.partition_point(|e| e.key.as_slice() < key);
    }

    fn next(&mut self) -> Option<E> {
        let e = self.entries.get(self.pos).cloned();
        if e.is_some() {
            self.pos += 1;
        }
        e
    }
}

/// `MergingIter`: the smallest head by a linear pass with `cmp_internal`;
/// on equal internal keys the earlier (newer) source wins.
struct OracleMerge {
    sources: Vec<OracleSource>,
    heads: Vec<Option<E>>,
}

impl OracleMerge {
    fn new(mut sources: Vec<OracleSource>, start: Option<&[u8]>) -> Self {
        let mut heads = Vec::with_capacity(sources.len());
        for s in &mut sources {
            if let Some(k) = start {
                s.seek(k);
            }
            heads.push(s.next());
        }
        OracleMerge { sources, heads }
    }

    fn next(&mut self) -> Option<E> {
        let mut best: Option<usize> = None;
        for (i, h) in self.heads.iter().enumerate() {
            let Some(e) = h else { continue };
            let better = match best.and_then(|b| self.heads[b].as_ref()) {
                None => true,
                Some(b) => cmp_internal(&e.key, e.seq, &b.key, b.seq) == Ordering::Less,
            };
            if better {
                best = Some(i);
            }
        }
        let i = best?;
        let next = self.sources[i].next();
        std::mem::replace(&mut self.heads[i], next)
    }
}

/// `iter::scan`.
fn oracle_scan(
    specs: &[Spec],
    snapshot: Seq,
    start: &[u8],
    end: Option<&[u8]>,
    limit: usize,
) -> Pairs {
    let mut out = Vec::new();
    if limit == 0 || end.is_some_and(|e| e <= start) {
        return out;
    }
    let sources = specs
        .iter()
        .map(|s| OracleSource {
            entries: s.entries(),
            pos: 0,
        })
        .collect();
    let mut it = OracleMerge::new(sources, Some(start));
    let mut done: Option<Vec<u8>> = None;
    while out.len() < limit {
        let Some(e) = it.next() else { break };
        if end.is_some_and(|end| e.key.as_slice() >= end) {
            break;
        }
        if e.seq > snapshot || done.as_deref() == Some(e.key.as_slice()) {
            continue;
        }
        match e.kind {
            Kind::Value => {
                done = Some(e.key.clone());
                out.push((e.key, e.value));
            }
            Kind::Tombstone => done = Some(e.key),
        }
    }
    out
}

/// The naive model: per user key, the newest version at or below
/// `snapshot`, dropped if a tombstone; then the range and the limit.
fn model_scan(all: &[E], snapshot: Seq, start: &[u8], end: Option<&[u8]>, limit: usize) -> Pairs {
    let mut newest: BTreeMap<&[u8], &E> = BTreeMap::new();
    for e in all.iter().filter(|e| e.seq <= snapshot) {
        let slot = newest.entry(e.key.as_slice()).or_insert(e);
        if e.seq > slot.seq {
            *slot = e;
        }
    }
    newest
        .into_iter()
        .filter(|(k, _)| *k >= start && end.is_none_or(|end| *k < end))
        .filter(|(_, e)| e.kind == Kind::Value)
        .take(limit)
        .map(|(k, e)| (k.to_vec(), e.value.clone()))
        .collect()
}

/// One scan: the oracle against the model, then the engine against the
/// oracle.
#[allow(clippy::too_many_arguments)]
fn check_scan(
    what: &str,
    specs: &[Spec],
    all: &[E],
    store: &Store,
    kernels: &'static Kernels,
    snapshot: Seq,
    start: &[u8],
    end: Option<&[u8]>,
    limit: usize,
) {
    let want = oracle_scan(specs, snapshot, start, end, limit);
    let model = model_scan(all, snapshot, start, end, limit);
    assert_eq!(
        want,
        model,
        "{what}: the oracle disagrees with the model (test bug) at snapshot {snapshot}, \
         start {}, end {:?}, limit {limit}",
        show(start),
        end.map(show)
    );
    let got = scan_sources(store.sources(), snapshot, start, end, limit, kernels);
    let got = match got {
        Ok(g) => g,
        Err(e) => panic!(
            "{what} [{}]: scan failed at snapshot {snapshot}, start {}, end {:?}, limit {limit}: {e}",
            kernels.level().name(),
            show(start),
            end.map(show)
        ),
    };
    if got != want {
        let first = got
            .iter()
            .zip(&want)
            .position(|(g, w)| g != w)
            .unwrap_or(got.len().min(want.len()));
        panic!(
            "{what} [{}]: scan differs from the oracle at snapshot {snapshot}, start {}, \
             end {:?}, limit {limit}; first difference at pair {first}\n  got  {}\n  want {}",
            kernels.level().name(),
            show(start),
            end.map(show),
            show_pairs(&got),
            show_pairs(&want)
        );
    }
}

// ---------------------------------------------------------------------------
// Random stores
// ---------------------------------------------------------------------------

/// Keys that stress the prefix compare: the empty key, zero runs, keys
/// tying on the 8-byte prefix with and without zero padding, `FF` runs
/// across the prefix boundary, and long keys sharing a prefix.
fn edge_keys() -> Vec<Vec<u8>> {
    let mut k: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"\0".to_vec(),
        b"\0\0".to_vec(),
        vec![0; 7],
        vec![0; 8],
        vec![0; 9],
        vec![0; 16],
        b"ab".to_vec(),
        b"ab\0".to_vec(),
        b"ab\0\0".to_vec(),
        b"ab\0\0\0\0\0\0".to_vec(),
        b"ab\0\0\0\0\0\0\0".to_vec(),
        b"ab\x01".to_vec(),
        b"abcdefg".to_vec(),
        b"abcdefg\0".to_vec(),
        b"abcdefg\0\0".to_vec(),
        b"abcdefgh".to_vec(),
        b"abcdefgh\0".to_vec(),
        b"abcdefgh\0\0".to_vec(),
        b"abcdefgh\x01".to_vec(),
        b"abcdefgh\xff".to_vec(),
        b"abcdefghi".to_vec(),
        b"abcdefghij".to_vec(),
        b"abcdefgi".to_vec(),
        b"abcdefg\xff".to_vec(),
        b"abcdefg\xff\xff".to_vec(),
    ];
    for n in [1usize, 2, 7, 8, 9, 15, 16, 17, 33] {
        k.push(vec![0xFF; n]);
    }
    let mut ff0 = vec![0xFF; 8];
    ff0.push(0);
    k.push(ff0);
    let mut ff7 = vec![0xFF; 7];
    ff7.push(0xFE);
    k.push(ff7);
    let mut long = b"commonpr".to_vec();
    long.extend(std::iter::repeat_n(b'x', 300));
    k.push(long.clone());
    long.push(0);
    k.push(long.clone());
    *long.last_mut().unwrap() = 1;
    k.push(long);
    let mut ffl = vec![0xFF; 8];
    ffl.extend(std::iter::repeat_n(0xFF, 120));
    k.push(ffl);
    k
}

/// A key pool: some edge keys and random keys built from a few 8-byte
/// stems plus short tails over a small alphabet, so that many keys tie on
/// their prefix.
fn key_pool(rng: &mut SimRng) -> Vec<Vec<u8>> {
    const ALPHA: [u8; 8] = [0x00, 0x01, b'a', b'b', 0x7F, 0x80, 0xFE, 0xFF];
    let edge = edge_keys();
    let mut pool: Vec<Vec<u8>> = edge.into_iter().filter(|_| rng.chance(1, 2)).collect();
    let stems: Vec<Vec<u8>> = (0..3)
        .map(|_| {
            (0..8)
                .map(|_| ALPHA[rng.below(ALPHA.len() as u64) as usize])
                .collect()
        })
        .collect();
    let n = 8 + rng.below(40);
    for _ in 0..n {
        let mut k = if rng.chance(3, 4) {
            let s = &stems[rng.below(stems.len() as u64) as usize];
            s[..rng.below(9) as usize].to_vec()
        } else {
            Vec::new()
        };
        for _ in 0..rng.below(13) {
            k.push(ALPHA[rng.below(ALPHA.len() as u64) as usize]);
        }
        pool.push(k);
    }
    pool.sort();
    pool.dedup();
    pool
}

/// A random store: specs (newest source first) and every entry.
fn random_store(seed: u64) -> (Vec<Spec>, Vec<E>) {
    let mut rng = SimRng::new(seed ^ 0x0019_5CA1_0000_0000);
    let pool = key_pool(&mut rng);
    let total = 20 + rng.below(300) as usize;
    // Source slots, newest first: memtables, L0 tables, levels.
    let mems = rng.below(4) as usize;
    let l0 = rng.below(4) as usize;
    let nlevels = rng.below(3) as usize;
    let nsources = (mems + l0 + nlevels).max(1);
    let mems = if mems + l0 + nlevels == 0 { 1 } else { mems };
    let lsm_order = seed.is_multiple_of(2);

    // Draw entries: key from the pool, kind, value (filled after seqs).
    let mut drawn: Vec<(usize, Vec<u8>, Kind)> = (0..total)
        .map(|_| {
            let key = pool[rng.below(pool.len() as u64) as usize].clone();
            let kind = if rng.chance(1, 4) {
                Kind::Tombstone
            } else {
                Kind::Value
            };
            (rng.below(nsources as u64) as usize, key, kind)
        })
        .collect();
    // Seqs: unique, never 0. In LSM order, a newer source holds higher
    // seqs; otherwise a random permutation.
    if lsm_order {
        drawn.sort_by_key(|d| std::cmp::Reverse(d.0));
    } else {
        for i in (1..drawn.len()).rev() {
            let j = rng.below(i as u64 + 1) as usize;
            drawn.swap(i, j);
        }
    }
    let top_is_max = rng.chance(1, 4);
    let mut per_source: Vec<Vec<E>> = vec![Vec::new(); nsources];
    let n = drawn.len();
    for (i, (src, key, kind)) in drawn.into_iter().enumerate() {
        let mut seq = i as Seq + 1;
        if top_is_max && i + 1 == n {
            seq = MAX_SEQ;
        }
        let value = match kind {
            Kind::Tombstone => Vec::new(),
            Kind::Value => {
                let mut v = seq.to_le_bytes().to_vec();
                let extra = rng.below(24) as usize;
                v.extend((0..extra).map(|j| (seq as u8).wrapping_add(j as u8)));
                if rng.chance(1, 16) {
                    v.clear(); // empty values are values, not tombstones
                }
                v
            }
        };
        per_source[src].push(E {
            key,
            seq,
            kind,
            value,
        });
    }
    let all: Vec<E> = per_source.iter().flatten().cloned().collect();

    let block_sizes = [0usize, 1, 64, 256, 4096];
    let bb = |rng: &mut SimRng| block_sizes[rng.below(block_sizes.len() as u64) as usize];
    let mut specs = Vec::new();
    for (i, mut v) in per_source.into_iter().enumerate() {
        sort_internal(&mut v);
        if i < mems {
            specs.push(Spec::Mem(v));
        } else if v.is_empty() {
            // A table holds at least one entry; an empty memtable stands in
            // for an empty source.
            specs.push(Spec::Mem(v));
        } else if i < mems + l0 {
            specs.push(Spec::Table(v, bb(&mut rng)));
        } else {
            // A level: cut at user-key boundaries into up to 4 tables.
            let want = 1 + rng.below(4) as usize;
            let mut tables: Vec<Vec<E>> = vec![Vec::new()];
            let distinct = {
                let mut d: Vec<&[u8]> = v.iter().map(|e| e.key.as_slice()).collect();
                d.dedup();
                d.len()
            };
            let per = distinct.div_ceil(want).max(1);
            let mut keys_in_cur = 0;
            let mut last: Option<Vec<u8>> = None;
            for e in v {
                if last.as_deref() != Some(e.key.as_slice()) {
                    if keys_in_cur == per {
                        tables.push(Vec::new());
                        keys_in_cur = 0;
                    }
                    keys_in_cur += 1;
                    last = Some(e.key.clone());
                }
                tables.last_mut().unwrap().push(e);
            }
            specs.push(Spec::Level(
                tables.into_iter().map(|t| (t, bb(&mut rng))).collect(),
            ));
        }
    }
    (specs, all)
}

/// Bounds to scan with: stored keys, keys just below and above them, and
/// some random ones.
fn bound_keys(all: &[E]) -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = vec![Vec::new(), vec![0xFF; 40]];
    for e in all {
        v.push(e.key.clone());
        let mut above = e.key.clone();
        above.push(0);
        v.push(above);
        if let Some(&last) = e.key.last() {
            let mut below = e.key.clone();
            below.pop();
            if last > 0 {
                below.push(last - 1);
                below.push(0xFF);
            }
            v.push(below);
        }
    }
    v.sort();
    v.dedup();
    v
}

/// Every snapshot at which visibility changes: 0, every seq, `MAX_SEQ`.
fn snapshots(all: &[E]) -> Vec<Seq> {
    let mut s: Vec<Seq> = all.iter().map(|e| e.seq).collect();
    s.push(0);
    s.push(MAX_SEQ);
    s.sort_unstable();
    s.dedup();
    s
}

fn random_limit(rng: &mut SimRng) -> usize {
    match rng.below(7) {
        0 => 0,
        1 => 1,
        2 => 2,
        3 => 3,
        4 => rng.below(40) as usize,
        _ => usize::MAX,
    }
}

/// The seeded differential at one SIMD level.
fn differential(seed: u64, kernels: &'static Kernels) {
    let (specs, all) = random_store(seed);
    let (_fs, store) = build(&specs, kernels);
    let bounds = bound_keys(&all);
    let mut rng = SimRng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x019);
    let pick = |rng: &mut SimRng| bounds[rng.below(bounds.len() as u64) as usize].clone();
    for snap in snapshots(&all) {
        check_scan(
            "full",
            &specs,
            &all,
            &store,
            kernels,
            snap,
            b"",
            None,
            usize::MAX,
        );
        let start = pick(&mut rng);
        let end = if rng.chance(1, 3) {
            None
        } else {
            Some(pick(&mut rng))
        };
        let limit = random_limit(&mut rng);
        check_scan(
            "range",
            &specs,
            &all,
            &store,
            kernels,
            snap,
            &start,
            end.as_deref(),
            limit,
        );
    }
    let snaps = snapshots(&all);
    for _ in 0..60 {
        let snap = snaps[rng.below(snaps.len() as u64) as usize];
        let start = pick(&mut rng);
        let end = match rng.below(4) {
            0 => None,
            1 => Some(start.clone()), // end == start: empty
            _ => Some(pick(&mut rng)),
        };
        let limit = random_limit(&mut rng);
        check_scan(
            "random",
            &specs,
            &all,
            &store,
            kernels,
            snap,
            &start,
            end.as_deref(),
            limit,
        );
    }
}

/// Acceptance 1 and 3: random multi-source stores, every snapshot, at every
/// SIMD level.
#[test]
fn scan_matches_the_oracle_at_every_simd_level() {
    for_each_seed("scan_matches_the_oracle_at_every_simd_level", 24, |seed| {
        for k in levels() {
            differential(seed, k);
        }
    });
}

/// The engine's scan does not depend on the SIMD level: every level gives
/// the scalar level's pairs (and so the oracle's).
#[test]
fn every_simd_level_gives_the_scalar_result() {
    for_each_seed("every_simd_level_gives_the_scalar_result", 8, |seed| {
        let (specs, all) = random_store(seed + 1000);
        let scalar = Kernels::for_level(SimdLevel::Scalar).unwrap();
        let (_fs, s0) = build(&specs, scalar);
        for k in levels() {
            let (_fs, sk) = build(&specs, k);
            for snap in snapshots(&all) {
                let a = scan_sources(s0.sources(), snap, b"", None, usize::MAX, scalar).unwrap();
                let b = scan_sources(sk.sources(), snap, b"", None, usize::MAX, k).unwrap();
                assert_eq!(
                    a,
                    b,
                    "level {} differs from scalar at snapshot {snap}",
                    k.level().name()
                );
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Fixed stores
// ---------------------------------------------------------------------------

fn e(key: &[u8], seq: Seq, kind: Kind) -> E {
    let value = match kind {
        Kind::Value => {
            let mut v = key.to_vec();
            v.extend_from_slice(&seq.to_le_bytes());
            v
        }
        Kind::Tombstone => Vec::new(),
    };
    E {
        key: key.to_vec(),
        seq,
        kind,
        value,
    }
}

/// Every scan the fixed tests run: full scans at every snapshot, and at a
/// few snapshots every start and end over the bound keys, with limits 1
/// and unbounded.
fn check_all(what: &str, specs: &[Spec]) {
    let all: Vec<E> = specs.iter().flat_map(Spec::entries).collect();
    let snaps = snapshots(&all);
    let bounds = bound_keys(&all);
    for k in levels() {
        let (_fs, store) = build(specs, k);
        for &snap in &snaps {
            check_scan(what, specs, &all, &store, k, snap, b"", None, usize::MAX);
            check_scan(what, specs, &all, &store, k, snap, b"", None, 1);
        }
        let some = [0, snaps[snaps.len() / 2], MAX_SEQ];
        for snap in some {
            for (i, start) in bounds.iter().enumerate() {
                check_scan(what, specs, &all, &store, k, snap, start, None, usize::MAX);
                check_scan(what, specs, &all, &store, k, snap, start, None, 1);
                let end = &bounds[(i * 7 + 3) % bounds.len()];
                check_scan(what, specs, &all, &store, k, snap, start, Some(end), 2);
            }
        }
    }
}

/// Spreads `entries` over five sources (memtable, memtable, L0 table, L0
/// table, a two-table level) by `pick(index)`, keeping each in internal
/// order. The level is cut at the middle user key.
fn spread(entries: Vec<E>, pick: impl Fn(usize, &E) -> usize, block_bytes: usize) -> Vec<Spec> {
    let mut parts: Vec<Vec<E>> = vec![Vec::new(); 5];
    for (i, e) in entries.into_iter().enumerate() {
        let p = pick(i, &e) % 5;
        parts[p].push(e);
    }
    for p in &mut parts {
        sort_internal(p);
    }
    let level = parts.pop().unwrap();
    let mut specs = Vec::new();
    for (i, p) in parts.into_iter().enumerate() {
        if i < 2 || p.is_empty() {
            specs.push(Spec::Mem(p));
        } else {
            specs.push(Spec::Table(p, block_bytes));
        }
    }
    if !level.is_empty() {
        let mut keys: Vec<&[u8]> = level.iter().map(|e| e.key.as_slice()).collect();
        keys.dedup();
        let mid = keys[keys.len() / 2].to_vec();
        let (lo, hi): (Vec<E>, Vec<E>) = level.into_iter().partition(|e| e.key < mid);
        let mut ts = Vec::new();
        for t in [lo, hi] {
            if !t.is_empty() {
                ts.push((t, block_bytes));
            }
        }
        specs.push(Spec::Level(ts));
    }
    specs
}

/// Every edge key with three versions (value, tombstone, value) whose seqs
/// interleave across sources, so prefix ties are decided by the bytes past
/// 8, then the length, then the seq.
#[test]
fn edge_keys_tie_on_prefix_and_resolve_by_rest_then_seq() {
    let keys = edge_keys();
    let mut entries = Vec::new();
    let mut seq = 1;
    for round in 0..3 {
        for k in &keys {
            let kind = if round == 1 {
                Kind::Tombstone
            } else {
                Kind::Value
            };
            entries.push(e(k, seq, kind));
            seq += 1;
        }
    }
    for bb in [0usize, 64, 4096] {
        // Versions of one key land in different sources, newest not always
        // in the newest source.
        let specs = spread(entries.clone(), |i, _| i * 3 + i / 7, bb);
        check_all("edge keys", &specs);
    }
}

/// One user key with versions in every source, seqs interleaved so the
/// newest visible version moves between sources as the snapshot moves.
#[test]
fn one_key_in_every_source_with_interleaved_seqs() {
    for key in [&b""[..], b"abcdefgh", b"abcdefgh\0", &[0xFF; 9]] {
        let entries: Vec<E> = (1..=40)
            .map(|s| {
                e(
                    key,
                    s,
                    if s % 5 == 0 {
                        Kind::Tombstone
                    } else {
                        Kind::Value
                    },
                )
            })
            .collect();
        let specs = spread(entries, |i, _| (i * 7) % 5, 64);
        check_all("one key", &specs);
    }
}

/// A long version chain of one key across many blocks of an L0 table and a
/// level, plus versions in a memtable, with its neighbours tying on the
/// prefix.
#[test]
fn long_version_chains_across_blocks() {
    let keys: [&[u8]; 3] = [b"chainkey", b"chainkey\0", b"chainkez"];
    let mut entries = Vec::new();
    let mut seq = 1;
    for _ in 0..200 {
        for k in keys {
            let kind = if seq % 11 == 0 {
                Kind::Tombstone
            } else {
                Kind::Value
            };
            entries.push(e(k, seq, kind));
            seq += 1;
        }
    }
    let all = entries.clone();
    let specs = spread(entries, |i, _| (i / 13) % 5, 64);
    for k in levels() {
        let (_fs, store) = build(&specs, k);
        for snap in (0..=seq).step_by(17).chain([MAX_SEQ]) {
            for start in [&b""[..], b"chainkey", b"chainkey\0", b"chainkez"] {
                for limit in [1, 2, usize::MAX] {
                    check_scan("chain", &specs, &all, &store, k, snap, start, None, limit);
                }
            }
        }
    }
}

/// Scan arguments at their edges: `limit` 0, `end <= start`, `start` past
/// every key, `end` at the first key, and the same store with no sources
/// holding entries.
#[test]
fn bounds_and_limits_at_their_edges() {
    let entries: Vec<E> = edge_keys()
        .iter()
        .enumerate()
        .map(|(i, k)| e(k, i as Seq + 1, Kind::Value))
        .collect();
    let all = entries.clone();
    let specs = spread(entries, |i, _| i, 256);
    for k in levels() {
        let (_fs, store) = build(&specs, k);
        let cases: Vec<Case<'_>> = vec![
            (b"", None, 0),
            (b"ab", Some(b"ab"), usize::MAX),
            (b"abcdefgh", Some(b"abcdefg"), usize::MAX),
            (b"abcdefgh", Some(b"abcdefgh\0"), usize::MAX),
            (b"", Some(b""), usize::MAX),
            (b"", Some(b"\0"), usize::MAX),
            (&[0xFF; 200], None, usize::MAX),
            (b"abcdefgh\0", Some(b"abcdefgh\x01"), usize::MAX),
        ];
        for (start, end, limit) in cases {
            check_scan("edges", &specs, &all, &store, k, MAX_SEQ, start, end, limit);
        }
        // No source holds an entry: only empty memtables.
        let empty = [Spec::Mem(Vec::new()), Spec::Mem(Vec::new())];
        let (_fs, es) = build(&empty, k);
        check_scan("empty", &empty, &[], &es, k, MAX_SEQ, b"", None, usize::MAX);
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// The footer's `filter_off`: the end of the data blocks.
fn data_end(bytes: &[u8]) -> usize {
    let f = &bytes[bytes.len() - 64..];
    u64::from_le_bytes(f[0x10..0x18].try_into().unwrap()) as usize
}

fn rewrite(fs: &Arc<dyn Fs>, p: &Path, bytes: &[u8]) {
    fs.remove(p).unwrap();
    let mut f = fs.create(p).unwrap();
    f.append(bytes).unwrap();
    f.sync().unwrap();
}

/// A flipped byte anywhere in a data block, of an L0 table or of the
/// second table of a level, makes a full scan an `Err`: never a panic, and
/// never `Ok` (every data block is read and checksummed by a full scan).
#[test]
fn corrupt_data_block_is_an_error_not_a_panic() {
    let entries: Vec<E> = (0..40u64)
        .map(|i| {
            let mut k = b"corruptk".to_vec();
            k.extend_from_slice(&i.to_be_bytes());
            e(
                &k,
                i + 1,
                if i % 6 == 5 {
                    Kind::Tombstone
                } else {
                    Kind::Value
                },
            )
        })
        .collect();
    let (lo, hi): (Vec<E>, Vec<E>) = entries.iter().cloned().partition(|x| x.seq <= 20);
    let mem: Vec<E> = vec![e(b"corruptk", 100, Kind::Value)];
    let k = gluon_simd::kernels();
    // (specs, file number of the table to corrupt): `build` numbers tables
    // from 2 in source order.
    let cases: Vec<(Vec<Spec>, u64)> = vec![
        (
            vec![Spec::Mem(mem.clone()), Spec::Table(entries.clone(), 128)],
            2,
        ),
        (
            vec![
                Spec::Mem(mem.clone()),
                Spec::Level(vec![(lo.clone(), 128), (hi.clone(), 128)]),
            ],
            3,
        ),
    ];
    for (specs, number) in cases {
        let (fs, built) = build(&specs, k);
        let path = table_path(Path::new(DIR), number);
        let good = fs.read_all(&path).unwrap();
        let end = data_end(&good);
        assert!(end > 0 && end < good.len());
        for off in 0..end {
            let mut bad = good.clone();
            bad[off] ^= 0x01 << (off % 8);
            rewrite(&fs, &path, &bad);
            // Every table reopened over the corrupted file system; data
            // blocks are verified when read, not at open.
            let store = built.reopen(&fs, k);
            let r = catch_unwind(AssertUnwindSafe(|| {
                scan_sources(store.sources(), MAX_SEQ, b"", None, usize::MAX, k)
            }));
            match r {
                Ok(Err(_)) => {}
                Ok(Ok(p)) => panic!(
                    "table {number}: byte {off} flipped, full scan returned Ok ({})",
                    show_pairs(&p)
                ),
                Err(p) => panic!(
                    "table {number}: byte {off} flipped, full scan panicked: {}",
                    panic_text(&*p)
                ),
            }
        }
        rewrite(&fs, &path, &good);
    }
}

// ---------------------------------------------------------------------------
// Db: the engine's own sources against the model
// ---------------------------------------------------------------------------

fn db_opts(rng: &mut SimRng) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 1024 + rng.below(4096) as usize;
        o.wal_segment_bytes = 4096;
        o.block_bytes = [0usize, 64, 256, 4096][rng.below(4) as usize];
        o.table_bytes = 1024 + rng.below(4096);
        o.l0_compaction_trigger = 2 + rng.below(4) as usize;
        o.level_base_bytes = 4096 + rng.below(8192);
        o.level_multiplier = 2 + rng.below(3);
        o.sync_writes = false;
        o.block_cache_bytes = [0u64, 4096, 1 << 20][rng.below(3) as usize];
        o
    }
}

/// `Db::scan` and `Db::scan_at` against the model, over a store built by
/// random puts, deletes, flushes and compactions (so memtables, L0 tables
/// and levels all hold versions), with snapshots held throughout.
#[test]
fn db_scan_matches_the_model() {
    for_each_seed("db_scan_matches_the_model", 12, |seed| {
        let mut rng = SimRng::new(seed ^ 0xDB19);
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        let db = Db::open(fs, Path::new("/db"), db_opts(&mut rng)).unwrap();
        let pool = key_pool(&mut rng);
        let mut all: Vec<E> = Vec::new();
        let mut last: Seq = 0;
        let mut snaps: Vec<(Snapshot, Seq)> = Vec::new();
        let ops = 200 + rng.below(600);
        for op in 0..ops {
            let key = pool[rng.below(pool.len() as u64) as usize].clone();
            match rng.below(100) {
                0..=59 => {
                    let mut v = format!("v{op}-").into_bytes();
                    v.extend(std::iter::repeat_n(b'.', rng.below(60) as usize));
                    last = db.put(&key, &v).unwrap();
                    all.push(E {
                        key,
                        seq: last,
                        kind: Kind::Value,
                        value: v,
                    });
                }
                60..=84 => {
                    last = db.delete(&key).unwrap();
                    all.push(E {
                        key,
                        seq: last,
                        kind: Kind::Tombstone,
                        value: Vec::new(),
                    });
                }
                85..=89 => db.flush().unwrap(),
                90..=92 => db.compact().unwrap(),
                93..=96 => snaps.push((db.snapshot(), last)),
                _ => {
                    if !snaps.is_empty() {
                        let i = rng.below(snaps.len() as u64) as usize;
                        snaps.swap_remove(i);
                    }
                }
            }
            if op % 25 == 0 || op + 1 == ops {
                let bounds = bound_keys(&all);
                let start = bounds[rng.below(bounds.len() as u64) as usize].clone();
                let end = if rng.chance(1, 2) {
                    None
                } else {
                    Some(bounds[rng.below(bounds.len() as u64) as usize].clone())
                };
                let limit = random_limit(&mut rng);
                let got = db.scan(&start, end.as_deref(), limit).unwrap();
                let want = model_scan(&all, last, &start, end.as_deref(), limit);
                assert_eq!(got, want, "Db::scan at op {op}, start {}", show(&start));
                let full = db.scan(b"", None, usize::MAX).unwrap();
                assert_eq!(
                    full,
                    model_scan(&all, last, b"", None, usize::MAX),
                    "full scan at op {op}"
                );
                for (s, seq) in &snaps {
                    let got = db.scan_at(s, &start, end.as_deref(), limit).unwrap();
                    let want = model_scan(&all, *seq, &start, end.as_deref(), limit);
                    assert_eq!(
                        got,
                        want,
                        "Db::scan_at({seq}) at op {op}, start {}",
                        show(&start)
                    );
                }
            }
        }
    });
}
