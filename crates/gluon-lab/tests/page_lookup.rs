//! Spike P1 acceptance tests (`the design notes`).
//!
//! - **A1, differential `get`:** `t1_*`. The page path equals a `BTreeMap`
//!   model and M0 `Table::get` for every probe and snapshot, with several
//!   versions per key, over key shapes 1 to 3 and over edge-case key sets.
//! - **A2, kernel agreement:** `t2_*`. Every available SIMD level returns
//!   exactly what the scalar path returns, for the fence search, `get`, and
//!   the in-page search started on the located page and its neighbours.
//! - **A3, canary:** `t3_*`. A fence search one page late must fail the A1
//!   model check.
//! - **Build item 1, the §1 layout:** `t4_*`. The header, columns, heaps and
//!   trailer fields that design 03 §1.2 and §1.3 fix, checked byte by byte
//!   where the spec is unambiguous.
//!
//! Key shapes follow the slice's numbering: 1 random 16 B, 2 sequential,
//! 3 `tenant:entity:id`. (D01 §11.1 numbers them differently.)
//!
//! Seeds: `GLUON_P1_SEEDS` sets how many seeds the randomized tests run
//! (default [`DEFAULT_SEEDS`]); `GLUON_P1_SEED` replays one seed. Every
//! failure message names its seed, or says the data set is fixed.
//!
//! Spec gaps, recorded rather than guessed:
//! - Whether the key heap repeats the 4 head bytes (D01 §6.1 says it does
//!   not; design 03 §1.3 does not say). Only the heap's prefix bytes, its
//!   length's role in the offsets, and `kend`'s last used and unused lanes
//!   are checked.
//! - `kinds` bytes of unused lanes are not stated for `GB2`; not checked.
//! - `UNIQUE_KEYS` on a page with `CONT_PREV` set (does entry 0 "share" a key
//!   with the previous page?) is not stated; checked only when `CONT_PREV` is
//!   clear.
//! - The trailer's `object_id` and checksum need an object seed (store uuid,
//!   shard, nonce) the spike does not have; not checked.
//! - A fence search one page *early* may be harmless if the in-page search
//!   scans forward; only one page *late* is required to fail (A3).
//! - Whether `finish` on an empty builder is an error is not stated; untested.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_lab::page::{Found, PAGE_SIZE, PAYLOAD_END, PageBuilder, PageSet};
use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::{Kind, MAX_SEQ, Seq, key_hash, tag};
use gluon_storage::testing::{Table, TableBuilder, TableOptions, table_path};

// ───────────────────────────── seeds and kernels ─────────────────────────────

const DEFAULT_SEEDS: u64 = 8;

/// `GLUON_P1_SEED` replays one seed; otherwise `0..GLUON_P1_SEEDS`.
fn seeds() -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_P1_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_P1_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(DEFAULT_SEEDS);
    (0..n).collect()
}

fn scalar() -> &'static Kernels {
    Kernels::for_level(SimdLevel::Scalar).expect("scalar kernels are always available")
}

/// Every level this CPU supports, scalar first.
fn levels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).expect("available level"))
        .collect()
}

// ───────────────────────────── model ─────────────────────────────

/// What a lookup returns, owned: `(seq, kind, value)` of the newest visible
/// version, tombstones included (as M0 `Table::get` returns them).
type Got = Option<(Seq, Kind, Vec<u8>)>;

fn own(f: Option<Found<'_>>) -> Got {
    f.map(|f| (f.seq, f.kind, f.value.to_vec()))
}

/// Naive oracle: user key -> versions, newest first.
#[derive(Debug, Default, Clone)]
struct Model(BTreeMap<Vec<u8>, Versions>);

/// One key's versions, newest first.
type Versions = BTreeMap<Reverse<Seq>, (Kind, Vec<u8>)>;

impl Model {
    fn put(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) {
        assert!((1..=MAX_SEQ).contains(&seq), "test bug: seq {seq}");
        assert!(key.len() <= 1024, "test bug: key of {} bytes", key.len());
        assert!(
            value.len() < 2048,
            "test bug: value of {} bytes",
            value.len()
        );
        let v = match kind {
            Kind::Value => value.to_vec(),
            Kind::Tombstone => Vec::new(),
        };
        let prev = self
            .0
            .entry(key.to_vec())
            .or_default()
            .insert(Reverse(seq), (kind, v));
        assert!(prev.is_none(), "test bug: duplicate (key, seq)");
    }

    fn contains(&self, key: &[u8]) -> bool {
        self.0.contains_key(key)
    }

    /// The newest version of `key` with `seq <= snapshot`.
    fn get(&self, key: &[u8], snapshot: Seq) -> Got {
        self.0
            .get(key)?
            .range(Reverse(snapshot)..)
            .next()
            .map(|(Reverse(s), (k, v))| (*s, *k, v.clone()))
    }

    /// Every entry in internal order: key ascending, seq descending.
    fn entries(&self) -> Vec<(&[u8], Seq, Kind, &[u8])> {
        self.0
            .iter()
            .flat_map(|(k, vs)| {
                vs.iter()
                    .map(move |(Reverse(s), (kind, v))| (k.as_slice(), *s, *kind, v.as_slice()))
            })
            .collect()
    }
}

// ───────────────────────────── data sets ─────────────────────────────

#[derive(Debug)]
struct Probe {
    key: Vec<u8>,
    snaps: Vec<Seq>,
}

#[derive(Debug)]
struct Dataset {
    /// Names the seed (and how to replay it) in every failure message.
    ctx: String,
    model: Model,
    probes: Vec<Probe>,
}

/// Probes: every stored key at every snapshot that matters (0, 1, `MAX_SEQ`,
/// and each version's `seq - 1`, `seq`, `seq + 1`), neighbours of stored
/// keys (extensions, truncations, increments), the given misses, and keys at
/// the extremes of the key space (empty, `00`, runs of `FF`).
fn probes_for(model: &Model, misses: Vec<Vec<u8>>, rng: &mut SimRng) -> Vec<Probe> {
    let mut map: BTreeMap<Vec<u8>, BTreeSet<Seq>> = BTreeMap::new();
    let ends: BTreeSet<Seq> = [0, 1, MAX_SEQ].into_iter().collect();
    for (key, versions) in &model.0 {
        let snaps = map.entry(key.clone()).or_default();
        snaps.extend(&ends);
        for Reverse(s) in versions.keys() {
            snaps.extend([s - 1, *s, (*s + 1).min(MAX_SEQ)]);
        }
        let lo = versions.keys().next_back().map(|r| r.0).unwrap_or(1);
        let hi = versions.keys().next().map(|r| r.0).unwrap_or(1);
        snaps.insert(lo + rng.below(hi - lo + 1));

        if rng.chance(1, 3) {
            let some = versions.keys().next().map(|r| r.0).unwrap_or(1);
            let mut neighbours = vec![
                [key.as_slice(), &[0x00]].concat(),
                [key.as_slice(), &[0xFF]].concat(),
            ];
            if !key.is_empty() {
                neighbours.push(key[..key.len() - 1].to_vec());
                let mut inc = key.clone();
                let last = inc.len() - 1;
                if inc[last] < 0xFF {
                    inc[last] += 1;
                    neighbours.push(inc);
                }
            }
            for n in neighbours {
                if n.len() <= 1024 {
                    map.entry(n).or_default().extend([0, some, MAX_SEQ]);
                }
            }
        }
    }
    let extremes: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x00],
        vec![0x00; 4],
        vec![0x7F, 0xFF, 0xFF, 0xFF],
        vec![0x80],
        vec![0xFF],
        vec![0xFF; 4],
        vec![0xFF; 5],
        vec![0xFF; 16],
        vec![0xFF; 1024],
    ];
    for key in misses.into_iter().chain(extremes) {
        let r = 1 + rng.below(MAX_SEQ);
        map.entry(key).or_default().extend([0, 1, r, MAX_SEQ]);
    }
    map.into_iter()
        .map(|(key, snaps)| Probe {
            key,
            snaps: snaps.into_iter().collect(),
        })
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// Shape 1: 16 random bytes, some with heads of `FF FF FF FF`.
    Random16,
    /// Shape 2: sequential 16-byte keys: big-endian `2 * i`, then 8 zero
    /// bytes (as `gluon-bench`'s `workload::key`); odd numbers are misses.
    Sequential,
    /// Shape 3: `tenantTTT:entityEEEEE:ID`, 26 to 52 bytes, one to three
    /// tenants, so every page's first head is "tena" and tenant boundaries
    /// fall inside pages.
    TenantEntityId,
}

const SHAPES: [Shape; 3] = [Shape::Random16, Shape::Sequential, Shape::TenantEntityId];

fn random_bytes(rng: &mut SimRng, n: usize) -> Vec<u8> {
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

fn sequential_key(n: u64) -> Vec<u8> {
    let mut k = n.to_be_bytes().to_vec();
    k.extend([0u8; 8]);
    k
}

struct ShapeGen {
    shape: Shape,
    tenants: u64,
    id_width: usize,
    seq_start: u64,
}

impl ShapeGen {
    fn new(shape: Shape, rng: &mut SimRng) -> ShapeGen {
        ShapeGen {
            shape,
            tenants: 1 + rng.below(3),
            id_width: 4 + rng.below(27) as usize,
            seq_start: rng.below(1 << 40),
        }
    }

    fn tenant_key(&self, rng: &mut SimRng, tenants: u64, entities: u64) -> Vec<u8> {
        let w = self.id_width;
        let id = rng.next_u64() % 10u64.pow(w.min(18) as u32);
        format!(
            "tenant{:03}:entity{:05}:{id:0w$}",
            rng.below(tenants),
            rng.below(entities)
        )
        .into_bytes()
    }

    /// The `i`-th stored key (shape 2), or a random one.
    fn key(&self, rng: &mut SimRng, i: u64) -> Vec<u8> {
        match self.shape {
            Shape::Random16 => {
                let mut k = random_bytes(rng, 16);
                match rng.below(100) {
                    0 => k = vec![0xFF; 16],
                    1..=3 => k[..4].fill(0xFF),
                    4 => k[..4].fill(0x00),
                    _ => {}
                }
                k
            }
            Shape::Sequential => sequential_key(2 * (self.seq_start + i)),
            Shape::TenantEntityId => self.tenant_key(rng, self.tenants, 60),
        }
    }

    /// A key that is probably not stored.
    fn miss(&self, rng: &mut SimRng, n_keys: u64) -> Vec<u8> {
        match self.shape {
            Shape::Random16 => random_bytes(rng, 16),
            Shape::Sequential => {
                let i = self.seq_start + rng.below(n_keys + 2);
                match rng.below(4) {
                    0 => sequential_key(2 * (self.seq_start + n_keys + rng.below(100))),
                    1 => sequential_key((2 * self.seq_start).saturating_sub(1 + rng.below(100))),
                    _ => sequential_key(2 * i + 1),
                }
            }
            Shape::TenantEntityId => self.tenant_key(rng, self.tenants + 2, 80),
        }
    }
}

/// Random versions for `key`: usually one, sometimes up to 6, now and then
/// 10 to 60 (which spans pages at 100-byte values). Seqs are distinct and
/// inside `[base, base + spread]`; about 15% are tombstones. Values are
/// mostly 100 bytes (the slice's value size), sometimes 0 to 300 or 2,047.
fn put_versions(model: &mut Model, rng: &mut SimRng, key: &[u8], base: Seq, spread: u64) {
    let versions = match rng.below(100) {
        0..=69 => 1,
        70..=94 => 2 + rng.below(5),
        _ => 10 + rng.below(51),
    };
    let mut seqs = BTreeSet::new();
    while seqs.len() < versions as usize {
        seqs.insert(base + rng.below(spread + 1));
    }
    for s in seqs {
        if rng.chance(3, 20) {
            model.put(key, s, Kind::Tombstone, b"");
        } else {
            let len = match rng.below(100) {
                0..=84 => 100,
                85..=96 => rng.below(301) as usize,
                97..=98 => 0,
                _ => 2047,
            };
            let v = random_bytes(rng, len);
            model.put(key, s, Kind::Value, &v);
        }
    }
}

/// A seeded data set of one key shape: 100 to 700 keys, several versions
/// for some, sequence numbers spread over a seed-chosen range (so every
/// `seq_w` occurs), and half as many misses as keys.
fn random_dataset(seed: u64, shape: Shape) -> Dataset {
    let mut rng = SimRng::new(seed ^ ((shape as u64 + 1) << 56) ^ 0x5031_0000);
    let ctx = format!("seed {seed} shape {shape:?} (replay with GLUON_P1_SEED={seed})");
    let n_keys = 100 + rng.below(600);
    let spread = [1_000, 1 << 20, 1 << 40, MAX_SEQ - 1][rng.below(4) as usize];
    let base = 1 + rng.below(MAX_SEQ - spread);
    let shape_gen = ShapeGen::new(shape, &mut rng);

    let mut model = Model::default();
    for i in 0..n_keys {
        let key = shape_gen.key(&mut rng, i);
        if model.contains(&key) {
            continue;
        }
        put_versions(&mut model, &mut rng, &key, base, spread);
    }
    let misses = (0..n_keys / 2)
        .map(|_| shape_gen.miss(&mut rng, n_keys))
        .collect();
    let probes = probes_for(&model, misses, &mut rng);
    Dataset { ctx, model, probes }
}

/// One user key with 300 versions spanning many pages (design 03 §1.8), a
/// second such key made of `FF` bytes (its head equals the padding value),
/// and short neighbours on both sides.
fn many_versions_dataset(seed: u64) -> Dataset {
    let mut rng = SimRng::new(seed ^ 0x3000_5031);
    let ctx = format!("seed {seed} many-versions (replay with GLUON_P1_SEED={seed})");
    let step = [1, 7, 1_000, 1 << 40][rng.below(4) as usize];
    let base = 1 + rng.below(1 << 20);
    let mut model = Model::default();
    model.put(b"a", base, Kind::Value, b"before");
    model.put(b"a", base + 1, Kind::Value, b"before-2");
    for hot in [&b"k"[..], &[0xFF; 4][..]] {
        for j in 0..300u64 {
            let s = base + j * step;
            if rng.chance(1, 10) {
                model.put(hot, s, Kind::Tombstone, b"");
            } else {
                let v = random_bytes(&mut rng, 100);
                model.put(hot, s, Kind::Value, &v);
            }
        }
    }
    model.put(b"k\x00", base + 5, Kind::Value, b"after-k");
    model.put(b"k\x00", base + 3, Kind::Tombstone, b"");
    model.put(&[0xFF; 5], base, Kind::Value, b"after-ff");
    model.put(b"z", MAX_SEQ, Kind::Value, b"last");
    let misses = vec![b"j".to_vec(), b"k\x01".to_vec(), vec![0xFF; 3]];
    let probes = probes_for(&model, misses, &mut rng);
    Dataset { ctx, model, probes }
}

/// Fixed edge cases: the empty key, `00` and `FF` runs (heads equal to the
/// padding value), keys that are prefixes of each other, 1,024-byte keys
/// with 2,047-byte values (one entry fills most of a page), `seq` of 1 and
/// `MAX_SEQ`, and runs of tiny entries that hit the 256-entry cap, one of
/// them a single key with 600 versions.
fn edge_dataset() -> Dataset {
    let mut rng = SimRng::new(0xED6E);
    let ctx = "fixed edge data set (no seed)".to_string();
    let mut model = Model::default();
    let sizes = [0usize, 1, 100, 2047];
    let mut keys: Vec<Vec<u8>> = vec![
        vec![0x00],
        vec![0x00, 0x00],
        vec![0x00; 4],
        vec![0x00; 5],
        vec![0x00; 1024],
        b"a".to_vec(),
        b"ab".to_vec(),
        b"abc".to_vec(),
        b"abcd".to_vec(),
        b"abcde".to_vec(),
        b"abcdf".to_vec(),
        vec![0x7F, 0xFF, 0xFF, 0xFF],
        vec![0x80],
        vec![0x80, 0x00],
        vec![0xFE, 0xFF, 0xFF, 0xFF, 0xFF],
        vec![0xFF],
        vec![0xFF; 2],
        vec![0xFF; 3],
        vec![0xFF; 4],
        [&[0xFF; 4][..], &[0x00]].concat(),
        vec![0xFF; 5],
        vec![0xFF; 1023],
        vec![0xFF; 1024],
    ];
    for tail in [
        [0u8, 0, 0, 0],
        [0, 0, 0, 1],
        [0x7F; 4],
        [0xFF, 0xFF, 0xFF, 0xFE],
        [0xFF; 4],
    ] {
        keys.push([&[b'p'; 1020][..], &tail].concat());
    }
    for (i, key) in keys.iter().enumerate() {
        let len = if key.len() == 1024 {
            2047
        } else {
            sizes[i % sizes.len()]
        };
        let v = random_bytes(&mut rng, len);
        model.put(key, [1, 77, MAX_SEQ][i % 3], Kind::Value, &v);
        if i % 4 == 0 {
            model.put(key, 50, Kind::Tombstone, b"");
        }
    }
    // The empty key: a tombstone above a value.
    model.put(b"", 20, Kind::Tombstone, b"");
    model.put(b"", 10, Kind::Value, b"empty-key");
    // 600 distinct tiny keys and 600 versions of one tiny key: pages close
    // on the 256-entry cap, not on bytes.
    for i in 0..600u16 {
        let [hi, lo] = i.to_be_bytes();
        model.put(&[b't', hi, lo], 5, Kind::Value, b"");
    }
    for s in 1..=600u64 {
        let kind = if s % 7 == 0 {
            Kind::Tombstone
        } else {
            Kind::Value
        };
        model.put(b"v", s, kind, b"");
    }
    let misses = vec![
        b"aa".to_vec(),
        b"abcc".to_vec(),
        vec![b't', 0x02, 0x58],
        vec![b'p'; 1024],
        [&[b'p'; 1020][..], &[0, 0, 0, 2]].concat(),
        vec![0xFF; 6],
        b"u".to_vec(),
    ];
    let probes = probes_for(&model, misses, &mut rng);
    Dataset { ctx, model, probes }
}

/// Smallest sets: one entry; one key with two versions.
fn tiny_datasets() -> Vec<Dataset> {
    let mut rng = SimRng::new(0x7171);
    let mut one = Model::default();
    one.put(b"only", 9, Kind::Value, b"v");
    let mut two = Model::default();
    two.put(&[0xFF; 4], 9, Kind::Value, b"new");
    two.put(&[0xFF; 4], 3, Kind::Value, b"old");
    [("one entry", one), ("one key, two versions", two)]
        .into_iter()
        .map(|(name, model)| {
            let probes = probes_for(&model, vec![b"onlz".to_vec(), b"onl".to_vec()], &mut rng);
            Dataset {
                ctx: format!("fixed data set '{name}' (no seed)"),
                model,
                probes,
            }
        })
        .collect()
}

// ───────────────────────────── builders ─────────────────────────────

fn build_pages(ds: &Dataset) -> PageSet {
    let mut b = PageBuilder::new();
    for (k, s, kind, v) in ds.model.entries() {
        b.add(k, s, kind, v)
            .unwrap_or_else(|e| panic!("{}: PageBuilder::add({}, {s}): {e}", ds.ctx, hex(k)));
    }
    b.finish()
        .unwrap_or_else(|e| panic!("{}: PageBuilder::finish: {e}", ds.ctx))
}

/// The same entries as an M0 table on `SimFs`, default options.
struct M0 {
    fs: Arc<dyn Fs>,
    path: PathBuf,
}

impl M0 {
    fn build(ds: &Dataset) -> M0 {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new("db")).unwrap();
        let path = table_path(Path::new("db"), 1);
        let mut b = TableBuilder::new(&fs, &path, 1, TableOptions::default())
            .unwrap_or_else(|e| panic!("{}: M0 TableBuilder::new: {e}", ds.ctx));
        for (k, s, kind, v) in ds.model.entries() {
            b.add(k, s, kind, v)
                .unwrap_or_else(|e| panic!("{}: M0 add: {e}", ds.ctx));
        }
        b.finish()
            .unwrap_or_else(|e| panic!("{}: M0 finish: {e}", ds.ctx));
        M0 { fs, path }
    }

    fn open(&self, kernels: &'static Kernels) -> Arc<Table> {
        Table::open_with_kernels(&self.fs, &self.path, 1, kernels).expect("open M0 table")
    }
}

// ───────────────────────────── checks ─────────────────────────────

fn hex(b: &[u8]) -> String {
    let shown: String = b.iter().take(24).map(|x| format!("{x:02x}")).collect();
    if b.len() > 24 {
        format!("{shown}..(len {})", b.len())
    } else {
        format!("{shown}(len {})", b.len())
    }
}

fn brief(g: &Got) -> String {
    match g {
        None => "None".into(),
        Some((s, k, v)) => format!("Some(seq {s}, {k:?}, {})", hex(v)),
    }
}

/// How a test looks a key up in a page set.
type Lookup = dyn Fn(&PageSet, &[u8], Seq, &'static Kernels) -> Got;

fn via_get(set: &PageSet, key: &[u8], snap: Seq, k: &'static Kernels) -> Got {
    own(set.get(key, snap, k))
}

/// The A3 canary: the fence search lands one page late.
fn via_fence_one_late(set: &PageSet, key: &[u8], snap: Seq, k: &'static Kernels) -> Got {
    let last = set.pages().len() - 1;
    let page = (set.locate(key, k) + 1).min(last);
    own(set.get_at(page, key, snap, k))
}

/// The A1 model check: every probe at every snapshot. Returns the number of
/// lookups checked, or the first mismatch.
fn check_against_model(
    ds: &Dataset,
    set: &PageSet,
    k: &'static Kernels,
    lookup: &Lookup,
) -> Result<usize, String> {
    let mut checked = 0;
    for p in &ds.probes {
        for &s in &p.snaps {
            let want = ds.model.get(&p.key, s);
            let got = lookup(set, &p.key, s, k);
            if got != want {
                return Err(format!(
                    "{} [{}]: get({}, snapshot {s}): pages {}, model {}",
                    ds.ctx,
                    k.level(),
                    hex(&p.key),
                    brief(&got),
                    brief(&want)
                ));
            }
            checked += 1;
        }
    }
    Ok(checked)
}

/// The A1 M0 check: the page path equals M0 `Table::get` at the same level.
fn check_against_m0(ds: &Dataset, set: &PageSet, table: &Table, k: &'static Kernels) {
    for p in &ds.probes {
        for &s in &p.snaps {
            let want = table
                .get(&p.key, s)
                .unwrap_or_else(|e| panic!("{} [{}]: M0 get: {e}", ds.ctx, k.level()));
            let got = own(set.get(&p.key, s, k));
            assert!(
                got == want,
                "{} [{}]: get({}, snapshot {s}): pages {}, M0 Table::get {}",
                ds.ctx,
                k.level(),
                hex(&p.key),
                brief(&got),
                brief(&want)
            );
        }
    }
}

/// A1 on one data set, at every available level.
fn run_differential(ds: &Dataset) {
    let set = build_pages(ds);
    assert!(!set.pages().is_empty(), "{}: no pages", ds.ctx);
    let m0 = M0::build(ds);
    for k in levels() {
        let n = check_against_model(ds, &set, k, &via_get).unwrap_or_else(|e| panic!("{e}"));
        assert!(n > 0, "{}: no lookups checked", ds.ctx);
        check_against_m0(ds, &set, &m0.open(k), k);
    }
}

/// A2 on one data set: every SIMD level against scalar, for the fence
/// search, `get`, and `get_at` from the located page and its neighbours
/// (inputs the composed path never makes, so wrong answers must agree too).
fn check_kernel_agreement(ds: &Dataset) {
    let set = build_pages(ds);
    let n = set.pages().len();
    let sc = scalar();
    let simd: Vec<&'static Kernels> = levels()
        .into_iter()
        .filter(|k| k.level() != SimdLevel::Scalar)
        .collect();
    for p in &ds.probes {
        let at = set.locate(&p.key, sc);
        assert!(
            at < n,
            "{}: locate({}) = {at} of {n} pages",
            ds.ctx,
            hex(&p.key)
        );
        let starts: BTreeSet<usize> = [at.saturating_sub(1), at, (at + 1).min(n - 1)].into();
        for &k in &simd {
            let lvl = k.level();
            assert_eq!(
                set.locate(&p.key, k),
                at,
                "{} [{lvl} vs scalar]: locate({})",
                ds.ctx,
                hex(&p.key)
            );
            for &s in &p.snaps {
                let want = own(set.get(&p.key, s, sc));
                let got = own(set.get(&p.key, s, k));
                assert!(
                    got == want,
                    "{} [{lvl} vs scalar]: get({}, snapshot {s}): {} vs {}",
                    ds.ctx,
                    hex(&p.key),
                    brief(&got),
                    brief(&want)
                );
                for &start in &starts {
                    let want = own(set.get_at(start, &p.key, s, sc));
                    let got = own(set.get_at(start, &p.key, s, k));
                    assert!(
                        got == want,
                        "{} [{lvl} vs scalar]: get_at(page {start}, {}, snapshot {s}): {} vs {}",
                        ds.ctx,
                        hex(&p.key),
                        brief(&got),
                        brief(&want)
                    );
                }
            }
        }
        // On a scalar-only host there is nothing to compare; still exercise
        // the scalar path so the test is not vacuous.
        for &s in &p.snaps {
            let _ = set.get(&p.key, s, sc);
        }
    }
}

// ───────────────────────────── A1: differential ─────────────────────────────

/// A1: shapes 1 to 3, seeded, against the model and M0, at every level.
#[test]
fn t1_differential_get_matches_model_and_m0() {
    for seed in seeds() {
        for shape in SHAPES {
            run_differential(&random_dataset(seed, shape));
        }
    }
}

/// A1: 300 versions of one key spanning pages, read at every snapshot.
#[test]
fn t1_differential_many_versions_span_pages() {
    for seed in seeds() {
        let ds = many_versions_dataset(seed);
        let set = build_pages(&ds);
        assert!(
            set.pages().len() >= 6,
            "{}: 600 versions of 100 B should span several pages, got {}",
            ds.ctx,
            set.pages().len()
        );
        run_differential(&ds);
    }
}

/// A1: fixed edge keys (empty, `00`/`FF` runs, prefixes, 1,024-byte keys,
/// 2,047-byte values, the 256-entry cap) and the smallest sets.
#[test]
fn t1_differential_edge_keys() {
    run_differential(&edge_dataset());
    for ds in tiny_datasets() {
        run_differential(&ds);
    }
}

/// The seams compose as documented: `get` is `get_at(locate)`, `locate` is
/// the fence index's search, and there is one fence per page.
#[test]
fn t1_get_is_fence_search_then_page_search() {
    let mut sets = vec![edge_dataset(), many_versions_dataset(0)];
    sets.push(random_dataset(0, Shape::TenantEntityId));
    for ds in &sets {
        let set = build_pages(ds);
        assert_eq!(set.fences().len(), set.pages().len(), "{}: fences", ds.ctx);
        for k in levels() {
            for p in &ds.probes {
                let at = set.locate(&p.key, k);
                assert_eq!(
                    set.fences().search(set.pages(), &p.key, k),
                    at,
                    "{} [{}]: locate({})",
                    ds.ctx,
                    k.level(),
                    hex(&p.key)
                );
                for &s in &p.snaps {
                    assert!(
                        own(set.get(&p.key, s, k)) == own(set.get_at(at, &p.key, s, k)),
                        "{} [{}]: get({}, {s}) != get_at(locate)",
                        ds.ctx,
                        k.level(),
                        hex(&p.key)
                    );
                }
            }
        }
    }
}

// ───────────────────────────── A2: kernel agreement ─────────────────────────────

/// A2: SIMD and scalar paths agree on every input, shapes 1 to 3.
#[test]
fn t2_kernels_agree_random_shapes() {
    for seed in seeds() {
        for shape in SHAPES {
            check_kernel_agreement(&random_dataset(seed, shape));
        }
    }
}

/// A2: SIMD and scalar paths agree on edge keys and spanning versions.
#[test]
fn t2_kernels_agree_edge_and_many_versions() {
    check_kernel_agreement(&edge_dataset());
    for ds in tiny_datasets() {
        check_kernel_agreement(&ds);
    }
    for seed in seeds() {
        check_kernel_agreement(&many_versions_dataset(seed));
    }
}

// ───────────────────────────── A3: canary ─────────────────────────────

/// A3: a fence search one page late fails the A1 model check, on every
/// seed and shape and at every level, while the real path passes it.
#[test]
fn t3_canary_fence_one_page_late_fails_differential() {
    for seed in seeds() {
        let mut sets: Vec<Dataset> = SHAPES
            .into_iter()
            .map(|shape| random_dataset(seed, shape))
            .collect();
        sets.push(many_versions_dataset(seed));
        for ds in &sets {
            let set = build_pages(ds);
            assert!(
                set.pages().len() >= 3,
                "{}: the canary needs several pages, got {}",
                ds.ctx,
                set.pages().len()
            );
            for k in levels() {
                check_against_model(ds, &set, k, &via_get).unwrap_or_else(|e| panic!("{e}"));
                let canary = check_against_model(ds, &set, k, &via_fence_one_late);
                assert!(
                    canary.is_err(),
                    "{} [{}]: a fence search one page late passed the differential check \
                     ({} lookups); the check cannot see fence bugs",
                    ds.ctx,
                    k.level(),
                    canary.unwrap_or(0)
                );
            }
        }
    }
}

// ───────────────────────────── build item 1: the §1 layout ─────────────────────────────

fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn le64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

fn align8(x: usize) -> usize {
    x.div_ceil(8) * 8
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// D01 §6.1: the stored head of `rest`, in file order.
fn stored_head(rest: &[u8]) -> [u8; 4] {
    let mut b = [0u8; 4];
    let valid = rest.len().min(4);
    b[..valid].copy_from_slice(&rest[..valid]);
    [b[3], b[2], b[1], b[0] ^ 0x80]
}

const PAD_HEAD: [u8; 4] = [0xFF, 0xFF, 0xFF, 0x7F];

fn seq_width(span: u64) -> usize {
    match span {
        0 => 0,
        1..=0xFF => 1,
        0x100..=0xFFFF => 2,
        0x1_0000..=0xFFFF_FFFF => 4,
        _ => 8,
    }
}

const UNIQUE_KEYS: u16 = 1 << 0;
const ALL_PLAIN: u16 = 1 << 1;
const CONT_PREV: u16 = 1 << 2;
const CONT_NEXT: u16 = 1 << 3;
const HAS_TOMBSTONE: u16 = 1 << 4;
const HAS_OVERFLOW: u16 = 1 << 5;

fn zeros(b: &[u8], from: usize, to: usize, what: &str, ctx: &str) {
    assert!(from <= to, "{ctx}: {what}: range {from}..{to}");
    assert!(
        b[from..to].iter().all(|&x| x == 0),
        "{ctx}: {what} ({from:#x}..{to:#x}) must be zero"
    );
}

/// Every header, column, heap and trailer field of design 03 §1.2 and §1.3
/// that the spec fixes, for every page of `set`.
fn check_layout(ds: &Dataset, set: &PageSet) {
    let entries = ds.model.entries();
    let pages = set.pages();
    assert!(!pages.is_empty(), "{}: no pages", ds.ctx);

    // Entry ranges, from each page's `n`.
    let mut ranges = Vec::new();
    let mut pos = 0usize;
    for (i, page) in pages.iter().enumerate() {
        assert_eq!(page.bytes().len(), PAGE_SIZE);
        let n = le16(page.bytes(), 0x04) as usize;
        assert!(
            (1..=256).contains(&n),
            "{} page {i}: n = {n}, want 1..=256",
            ds.ctx
        );
        ranges.push(pos..pos + n);
        pos += n;
    }
    assert_eq!(
        pos,
        entries.len(),
        "{}: pages hold {pos} of {} entries",
        ds.ctx,
        entries.len()
    );

    for (i, page) in pages.iter().enumerate() {
        let b = page.bytes();
        let ctx = format!("{} page {i}", ds.ctx);
        let range = ranges[i].clone();
        let es = &entries[range.clone()];
        let n = es.len();
        let first = es[0].0;
        let last = es[n - 1].0;

        // Header.
        assert_eq!(b[0x00], 0x02, "{ctx}: layout");
        assert_eq!(b[0x01], 0, "{ctx}: kind (data)");
        let flags = le16(b, 0x02);
        assert_eq!(flags & !0x3F, 0, "{ctx}: unknown flag bits {flags:#x}");
        let cp = common_prefix(first, last);
        assert_eq!(le16(b, 0x06) as usize, cp, "{ctx}: cp_len");
        let seq_base = es.iter().map(|e| e.1).min().unwrap();
        let seq_max = es.iter().map(|e| e.1).max().unwrap();
        let seq_w = seq_width(seq_max - seq_base);
        assert_eq!(b[0x08] as usize, seq_w, "{ctx}: seq_w");
        assert_eq!(b[0x09], 0, "{ctx}: ilevel");
        assert_eq!(le16(b, 0x16), 0, "{ctx}: reserved 0x16");
        assert_eq!(le64(b, 0x18), seq_base, "{ctx}: seq_base");
        assert_eq!(le64(b, 0x20), seq_max, "{ctx}: seq_max");
        assert_eq!(le32(b, 0x28), 0, "{ctx}: aux");
        zeros(b, 0x2C, 0x40, "header reserved", &ctx);

        // Flags.
        let prev_last = (i > 0).then(|| entries[range.start - 1].0);
        let next_first = entries.get(range.end).map(|e| e.0);
        let cont_prev = prev_last == Some(first);
        let cont_next = next_first == Some(last);
        assert_eq!(flags & CONT_PREV != 0, cont_prev, "{ctx}: CONT_PREV");
        assert_eq!(flags & CONT_NEXT != 0, cont_next, "{ctx}: CONT_NEXT");
        let tombs = es.iter().any(|e| e.2 == Kind::Tombstone);
        assert_eq!(flags & HAS_TOMBSTONE != 0, tombs, "{ctx}: HAS_TOMBSTONE");
        assert_eq!(flags & HAS_OVERFLOW, 0, "{ctx}: HAS_OVERFLOW");
        if !cont_prev {
            let unique = es.windows(2).all(|w| w[0].0 != w[1].0);
            assert_eq!(flags & UNIQUE_KEYS != 0, unique, "{ctx}: UNIQUE_KEYS");
        }
        let plain = es.iter().all(|e| e.2 == Kind::Value && e.0.len() - cp >= 4);
        assert_eq!(flags & ALL_PLAIN != 0, plain, "{ctx}: ALL_PLAIN");

        // Section offsets (derived from n, seq_w, kheap_len, vheap_len).
        let g = n.div_ceil(16);
        let groups_end = 0x80 + 128 * g;
        let seq_off = le16(b, 0x0A) as usize;
        let vend_off = le16(b, 0x0C) as usize;
        let kheap_off = le16(b, 0x0E) as usize;
        let kheap_len = le16(b, 0x10) as usize;
        let vheap_off = le16(b, 0x12) as usize;
        let vheap_len = le16(b, 0x14) as usize;
        let after_seq = groups_end + n * seq_w;
        assert_eq!(
            seq_off,
            if seq_w == 0 { 0 } else { groups_end },
            "{ctx}: seq_off"
        );
        assert_eq!(vend_off, align8(after_seq), "{ctx}: vend_off");
        assert_eq!(kheap_off, align8(vend_off + 2 * n), "{ctx}: kheap_off");
        assert!(
            kheap_len >= cp,
            "{ctx}: kheap_len {kheap_len} < cp_len {cp}"
        );
        assert_eq!(vheap_off, align8(kheap_off + kheap_len), "{ctx}: vheap_off");
        let values: Vec<u8> = es.iter().flat_map(|e| e.3.iter().copied()).collect();
        assert_eq!(vheap_len, values.len(), "{ctx}: vheap_len");
        let vheap_end = vheap_off + vheap_len;
        assert!(
            vheap_end <= PAYLOAD_END,
            "{ctx}: value heap ends at {vheap_end:#x}"
        );
        zeros(b, after_seq, vend_off, "gap after seq column", &ctx);
        zeros(b, vend_off + 2 * n, kheap_off, "gap after value ends", &ctx);
        zeros(
            b,
            kheap_off + kheap_len,
            vheap_off,
            "gap after key heap",
            &ctx,
        );
        zeros(b, vheap_end, PAYLOAD_END, "payload after value heap", &ctx);

        // Hints: the stored head of each group's last entry; padding after.
        for j in 0..16 {
            let want = if j < g {
                let last_in_group = (16 * j + 15).min(n - 1);
                stored_head(&es[last_in_group].0[cp..])
            } else {
                PAD_HEAD
            };
            assert_eq!(b[0x40 + 4 * j..0x44 + 4 * j], want, "{ctx}: hints[{j}]");
        }

        // Groups: heads, tags, kend (last used lane and unused lanes), kinds.
        let mut prev_kend = cp;
        for gi in 0..g {
            let at = 0x80 + 128 * gi;
            for lane in 0..16 {
                let idx = 16 * gi + lane;
                let head = &b[at + 4 * lane..at + 4 * lane + 4];
                let tag_b = b[at + 0x40 + lane];
                let kend = le16(b, at + 0x50 + 2 * lane) as usize;
                if idx < n {
                    let (key, _, kind, _) = es[idx];
                    let rest = &key[cp..];
                    assert_eq!(head, stored_head(rest), "{ctx}: head of entry {idx}");
                    assert_eq!(tag_b, tag(key_hash(key)), "{ctx}: tag of entry {idx}");
                    assert!(
                        kend >= prev_kend && kend <= kheap_len,
                        "{ctx}: kend[{idx}] = {kend} (previous {prev_kend}, heap {kheap_len})"
                    );
                    prev_kend = kend;
                    let code = match kind {
                        Kind::Value => 0u8,
                        Kind::Tombstone => 1,
                    };
                    let global = range.start + idx;
                    let same_key = global > 0 && entries[global - 1].0 == key;
                    let want = code
                        | ((4 - rest.len().min(4)) as u8) << 3
                        | if same_key { 0x80 } else { 0 };
                    assert_eq!(b[at + 0x70 + lane], want, "{ctx}: kinds of entry {idx}");
                } else {
                    assert_eq!(head, PAD_HEAD, "{ctx}: unused head lane {idx}");
                    assert_eq!(tag_b, 0, "{ctx}: unused tag lane {idx}");
                    assert_eq!(kend, kheap_len, "{ctx}: unused kend lane {idx}");
                }
            }
        }
        assert_eq!(
            prev_kend, kheap_len,
            "{ctx}: the last key suffix ends the key heap"
        );

        // Seq column, value ends, the key heap's prefix, the value heap.
        for (idx, e) in es.iter().enumerate() {
            if seq_w > 0 {
                let mut d = [0u8; 8];
                d[..seq_w].copy_from_slice(&b[seq_off + idx * seq_w..seq_off + (idx + 1) * seq_w]);
                assert_eq!(
                    u64::from_le_bytes(d),
                    e.1 - seq_base,
                    "{ctx}: seq of entry {idx}"
                );
            }
        }
        let mut end = 0usize;
        for (idx, e) in es.iter().enumerate() {
            end += e.3.len();
            assert_eq!(
                le16(b, vend_off + 2 * idx) as usize,
                end,
                "{ctx}: vend[{idx}]"
            );
        }
        assert_eq!(
            &b[kheap_off..kheap_off + cp],
            &first[..cp],
            "{ctx}: key heap prefix"
        );
        assert_eq!(
            &b[vheap_off..vheap_end],
            values.as_slice(),
            "{ctx}: value heap"
        );

        // Trailer (§1.2): page_no, page_type 1 (data), codec 0, reserved 0.
        assert_eq!(le32(b, 0xFF0) as usize, i, "{ctx}: page_no");
        assert_eq!(b[0xFF4], 1, "{ctx}: page_type");
        assert_eq!(b[0xFF5], 0, "{ctx}: codec");
        assert_eq!(le16(b, 0xFF6), 0, "{ctx}: trailer reserved");
    }
}

/// Build item 1: pages carry the §1.3 data-page layout and the §1.2 trailer.
#[test]
fn t4_pages_have_gb2_layout() {
    check_layout(&edge_dataset(), &build_pages(&edge_dataset()));
    for ds in tiny_datasets() {
        check_layout(&ds, &build_pages(&ds));
    }
    for seed in seeds() {
        let ds = many_versions_dataset(seed);
        check_layout(&ds, &build_pages(&ds));
        for shape in SHAPES {
            let ds = random_dataset(seed, shape);
            check_layout(&ds, &build_pages(&ds));
        }
    }
}
