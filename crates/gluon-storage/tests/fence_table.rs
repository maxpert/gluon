//! Slice 017 inside `Table`: the fence index is built at `Table::open` from
//! the index block, and the block positions `get` and `seek` resolve to
//! equal `partition_point` over the index entries (requirement 2), at
//! every SIMD level (requirement 4). `get` and seek results match a model
//! of the table's entries. The table's bytes do not change (requirement 5).
//!
//! Hooks used (slice 017 stubs): `Table::block_count`, `Table::index_entry`
//! (the oracle's input), `Table::resolve_get_position` and
//! `Table::resolve_seek_position` (the fence search `resolve_get` and
//! `resolve_seek` use), `Table::fence_memory_bytes` and
//! `Table::index_memory_bytes` (requirement 3).
//!
//! Seeds: `GLUON_FENCE_SEEDS` (default 6 here), `GLUON_FENCE_SEED=n`
//! replays one. Every failure prints its seed.

use std::cmp::Ordering;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::fence::{FenceIndex, FenceKeys};
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::{Kind, MAX_SEQ, Seq, cmp_internal};
use gluon_storage::testing::{Table, TableBuilder, TableOptions, table_path};

// ───────────────────────────── harness ─────────────────────────────

const DEFAULT_SEEDS: u64 = 6;

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

fn seeds() -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_FENCE_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_FENCE_SEEDS").unwrap_or(DEFAULT_SEEDS)).collect()
}

fn all_kernels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).expect("available level"))
        .collect()
}

fn show(k: &[u8]) -> String {
    let mut s = String::new();
    for b in &k[..k.len().min(40)] {
        let _ = write!(s, "{b:02x}");
    }
    if k.len() > 40 {
        let _ = write!(s, "..({} B)", k.len());
    }
    if s.is_empty() {
        s.push_str("<empty>");
    }
    s
}

/// A table entry: key, seq, kind, value.
type Ent = (Vec<u8>, Seq, Kind, Vec<u8>);

fn sort_dedup(v: &mut Vec<Ent>) {
    v.sort_by(|a, b| cmp_internal(&a.0, a.1, &b.0, b.1));
    v.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
}

fn sim() -> (SimFs, Arc<dyn Fs>) {
    let sim = SimFs::new();
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    fs.create_dir_all(Path::new("db")).unwrap();
    (sim, fs)
}

/// Writes `entries` (internal order) as table `number`.
fn write_table(fs: &Arc<dyn Fs>, number: u64, entries: &[Ent], block_bytes: usize) {
    let path = table_path(Path::new("db"), number);
    // The filter density is pinned at the value the golden table was
    // recorded with (the default before slice 051 raised it to 11,000):
    // the golden pins the format, not the default.
    let opts = TableOptions {
        block_bytes,
        filter_millibits_per_key: 10_000,
    };
    let mut b = TableBuilder::new(fs, &path, number, opts).unwrap();
    for (k, s, kind, v) in entries {
        b.add(k, *s, *kind, v).unwrap();
    }
    b.finish().unwrap();
}

/// The table's index entries, read through `index_entry`.
#[derive(Debug)]
struct Index(Vec<(Vec<u8>, Seq)>);

impl FenceKeys for Index {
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

fn index_of(t: &Table) -> Index {
    let n = t.block_count();
    let v: Vec<(Vec<u8>, Seq)> = (0..n)
        .map(|i| {
            let (k, s) = t.index_entry(i).expect("index entry below block_count");
            (k.to_vec(), s)
        })
        .collect();
    assert!(t.index_entry(n).is_none());
    Index(v)
}

fn model_get(entries: &[Ent], key: &[u8], snap: Seq) -> Option<(Seq, Kind, Vec<u8>)> {
    entries
        .iter()
        .find(|e| e.0 == key && e.1 <= snap)
        .map(|e| (e.1, e.2, e.3.clone()))
}

/// Probe keys: every entry key and its neighbours, plus edges.
fn probe_keys(entries: &[Ent], rng: &mut SimRng, budget: usize) -> Vec<Vec<u8>> {
    let mut keys: Vec<Vec<u8>> = vec![vec![], vec![0], vec![0xFF], vec![0xFF; 9], vec![0xFF; 70]];
    let n = entries.len();
    let idxs: Vec<usize> = if n <= budget {
        (0..n).collect()
    } else {
        (0..8)
            .chain(n - 8..n)
            .chain((0..budget).map(|_| rng.below(n as u64) as usize))
            .collect()
    };
    for i in idxs {
        let k = &entries[i].0;
        keys.push(k.clone());
        let mut a = k.clone();
        a.push(0);
        keys.push(a);
        let mut b = k.clone();
        b.extend_from_slice(&[0xFF; 9]);
        keys.push(b);
        if let Some((&last, init)) = k.split_last() {
            keys.push(init.to_vec());
            if last > 0 {
                let mut c = init.to_vec();
                c.push(last - 1);
                c.push(0xFF);
                keys.push(c);
            }
        }
    }
    keys
}

/// Opens table `number` at every level and checks the resolved positions
/// against `partition_point`, and `get` and seek against the model.
fn check_table(ctx: &str, fs: &Arc<dyn Fs>, number: u64, entries: &[Ent], rng: &mut SimRng) {
    let path = table_path(Path::new("db"), number);
    let keys = probe_keys(entries, rng, 800);
    for k in all_kernels() {
        let level = k.level();
        let t = Table::open_with_kernels(fs, &path, number, k)
            .unwrap_or_else(|e| panic!("{ctx}: level {level}: open: {e}"));
        let idx = index_of(&t);
        assert!(idx.0.len() == t.block_count());

        for key in &keys {
            // Snapshots: edges and the seqs of this key's versions, +-1.
            let mut snaps = vec![0, 1, MAX_SEQ];
            for e in entries.iter().filter(|e| e.0 == *key).take(8) {
                snaps.extend([e.1, e.1.saturating_sub(1), (e.1 + 1).min(MAX_SEQ)]);
            }
            for snap in snaps {
                let want = idx
                    .0
                    .partition_point(|(ik, is)| cmp_internal(ik, *is, key, snap) == Ordering::Less);
                let got = t.resolve_get_position(key, snap);
                if got != want {
                    panic!(
                        "{ctx}: level {level}: resolve_get_position({}, {snap}) = {got}, \
                         partition_point = {want} of {} blocks",
                        show(key),
                        idx.0.len()
                    );
                }
                let got = t
                    .get(key, snap)
                    .unwrap_or_else(|e| panic!("{ctx}: level {level}: get: {e}"));
                assert_eq!(
                    got,
                    model_get(entries, key, snap),
                    "{ctx}: level {level}: get({}, {snap})",
                    show(key)
                );
            }
            let want = idx
                .0
                .partition_point(|(ik, _)| ik.as_slice() < key.as_slice());
            let got = t.resolve_seek_position(key);
            if got != want {
                panic!(
                    "{ctx}: level {level}: resolve_seek_position({}) = {got}, \
                     partition_point = {want} of {} blocks",
                    show(key),
                    idx.0.len()
                );
            }
            let mut it = t.iter();
            it.seek(key).unwrap();
            let got = it.next().unwrap().map(|e| (e.key, e.seq));
            let want = entries
                .iter()
                .find(|e| e.0.as_slice() >= key.as_slice())
                .map(|e| (e.0.clone(), e.1));
            assert_eq!(got, want, "{ctx}: level {level}: seek({})", show(key));
        }
    }
}

// ───────────────────────────── key sets ─────────────────────────────

fn shape2(i: u64) -> Vec<u8> {
    let mut k = (2 * i).to_be_bytes().to_vec();
    k.extend_from_slice(&[0; 8]);
    k
}

fn shape3(t: u64, e: u64, id: u64) -> Vec<u8> {
    format!("tenant{t:03}:entity{e:05}:{id:08}").into_bytes()
}

fn gen_key(rng: &mut SimRng, shape: u64, n: u64) -> Vec<u8> {
    match shape {
        0 => (0..16).map(|_| rng.next_u64() as u8).collect(),
        1 => shape2(rng.below(4 * n + 4)),
        2 => shape3(rng.below(100), rng.below(n / 16 + 2), rng.below(16)),
        _ => {
            // `FF` runs and zero tails.
            let mut k = vec![0xFF; rng.below(12) as usize];
            k.push([0x00, 0x01, 0xFE, 0xFF][rng.below(4) as usize]);
            k.extend(std::iter::repeat_n(0u8, rng.below(6) as usize));
            k
        }
    }
}

/// About `n` entries of `shape`, some keys at several versions, values
/// and tombstones.
fn gen_entries(rng: &mut SimRng, shape: u64, n: usize) -> Vec<Ent> {
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        let k = gen_key(rng, shape, n as u64);
        let versions = if rng.chance(2, 3) {
            1
        } else {
            2 + rng.below(6)
        };
        for _ in 0..versions {
            let s = 1 + rng.below(1 << 40);
            let kind = if rng.chance(1, 6) {
                Kind::Tombstone
            } else {
                Kind::Value
            };
            let val = if kind == Kind::Value {
                s.to_le_bytes()[..1 + rng.below(8) as usize].to_vec()
            } else {
                Vec::new()
            };
            v.push((k.clone(), s, kind, val));
        }
    }
    sort_dedup(&mut v);
    v
}

// ───────────────────────────── tests ─────────────────────────────

/// Random tables of shapes 1-3 and `FF` runs, with blocks of 1 entry (every
/// version its own block, so a key's versions span blocks), 64 and 300
/// bytes.
#[test]
fn table_positions_match_partition_point() {
    for seed in seeds() {
        let mut rng = SimRng::new(seed ^ 0x7AB1_E017);
        let (_sim, fs) = sim();
        for shape in 0..4 {
            for (j, block_bytes) in [1usize, 64, 300].into_iter().enumerate() {
                let n = 1 + rng.below(800) as usize;
                let entries = gen_entries(&mut rng, shape, n);
                let number = 1 + 10 * shape + j as u64;
                write_table(&fs, number, &entries, block_bytes);
                let ctx = format!(
                    "seed {seed}: shape {shape}, {} entries, block_bytes {block_bytes}",
                    entries.len()
                );
                check_table(&ctx, &fs, number, &entries, &mut rng);
            }
        }
    }
}

/// A key whose versions end several consecutive blocks: every snapshot
/// from 0 to past the newest seq lands on the block holding the newest
/// visible version.
#[test]
fn table_key_spanning_blocks_at_several_seqs() {
    let (_sim, fs) = sim();
    let mut entries: Vec<Ent> = vec![(b"a".to_vec(), 3, Kind::Value, b"a".to_vec())];
    for s in (1..=60).rev() {
        let kind = if s % 7 == 0 {
            Kind::Tombstone
        } else {
            Kind::Value
        };
        let v = if kind == Kind::Value {
            vec![s as u8; 40]
        } else {
            Vec::new()
        };
        entries.push((b"hot".to_vec(), s, kind, v));
    }
    entries.push((b"hot\x00".to_vec(), 9, Kind::Value, b"x".to_vec()));
    entries.push((b"z".to_vec(), 1, Kind::Value, b"z".to_vec()));
    sort_dedup(&mut entries);
    for block_bytes in [1usize, 64, 200] {
        let number = block_bytes as u64;
        write_table(&fs, number, &entries, block_bytes);
        let mut rng = SimRng::new(number);
        check_table(
            &format!("hot key, block_bytes {block_bytes}"),
            &fs,
            number,
            &entries,
            &mut rng,
        );
        let t = Table::open(&fs, &table_path(Path::new("db"), number), number).unwrap();
        for snap in 0..=62 {
            assert_eq!(
                t.get(b"hot", snap).unwrap(),
                model_get(&entries, b"hot", snap),
                "block_bytes {block_bytes}: get(hot, {snap})"
            );
        }
    }
}

/// Twenty thousand one-entry blocks of shape-3 keys.
#[test]
fn table_with_twenty_thousand_blocks() {
    let (_sim, fs) = sim();
    let mut entries: Vec<Ent> = Vec::new();
    let mut s = 1;
    for t in 0..50 {
        for e in 0..25 {
            for id in 0..16 {
                entries.push((shape3(t, e, 2 * id), s, Kind::Value, vec![1]));
                s += 1;
            }
        }
    }
    sort_dedup(&mut entries);
    assert_eq!(entries.len(), 20_000);
    write_table(&fs, 77, &entries, 1);
    let mut rng = SimRng::new(77);
    check_table("20k blocks, shape 3", &fs, 77, &entries, &mut rng);
    let t = Table::open(&fs, &table_path(Path::new("db"), 77), 77).unwrap();
    assert_eq!(t.block_count(), 20_000);
}

/// Requirement 3: the table reports the fence index's memory, counted
/// within its index memory. The fence is the one `FenceIndex::build` makes
/// from the table's index entries.
#[test]
fn table_reports_fence_memory() {
    let (_sim, fs) = sim();
    let mut rng = SimRng::new(3);
    for (number, n) in [(1u64, 1usize), (2, 17), (3, 3000)] {
        let entries = gen_entries(&mut rng, 2, n);
        write_table(&fs, number, &entries, 64);
        let t = Table::open(&fs, &table_path(Path::new("db"), number), number).unwrap();
        let idx = index_of(&t);
        let fence = t.fence_memory_bytes();
        assert!(fence > 0, "table {number}: fence memory is 0");
        assert_eq!(
            fence,
            FenceIndex::build(&idx).memory_bytes(),
            "table {number}: fence memory differs from a fence built over its index"
        );
        let key_bytes: usize = idx.0.iter().map(|(k, _)| k.len()).sum();
        assert!(
            t.index_memory_bytes() >= fence + key_bytes,
            "table {number}: index memory {} does not count the fence ({fence}) and the \
             index keys ({key_bytes})",
            t.index_memory_bytes()
        );
    }
}

/// XXH3-64 (seed 0) of the golden table's file, computed on main before
/// slice 017. The fence index is built in memory only, so the bytes must
/// not change.
const GOLDEN_TABLE_XXH3: u64 = 0x7b66_6402_762e_1f9b;

/// Requirement 5: no format change. A fixed table's bytes hash to the value
/// pinned before the slice.
#[test]
fn table_bytes_unchanged() {
    let (_sim, fs) = sim();
    let mut entries: Vec<Ent> = Vec::new();
    for t in 0..4 {
        for e in 0..5 {
            for id in 0..6 {
                let k = shape3(t, e, id);
                let s = 1000 - (t * 100 + e * 10 + id);
                entries.push((k.clone(), s, Kind::Value, format!("v{s}").into_bytes()));
                if id % 3 == 0 {
                    entries.push((k, s / 2, Kind::Tombstone, Vec::new()));
                }
            }
        }
    }
    entries.push((vec![0xFF; 9], 7, Kind::Value, b"ff".to_vec()));
    sort_dedup(&mut entries);
    write_table(&fs, 42, &entries, 128);
    let f = fs.open(&table_path(Path::new("db"), 42)).unwrap();
    let mut buf = vec![0u8; f.len() as usize];
    f.read_exact_at(0, &mut buf).unwrap();
    let h = xxhash_rust::xxh3::xxh3_64_with_seed(&buf, 0);
    assert_eq!(
        h,
        GOLDEN_TABLE_XXH3,
        "golden table hash {h:#018x} ({} bytes)",
        buf.len()
    );
}
