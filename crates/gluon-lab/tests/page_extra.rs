//! Spike P1, tests added by the implementer (the red tests in
//! `page_lookup.rs` are frozen):
//!
//! - deep fence trees (three and more levels), which the red data sets are
//!   too small to reach, against a `BTreeMap` model at every SIMD level,
//!   including key sets built to make heads tie inside fence nodes;
//! - the file path (`FilePages`, separator ties, page-in verification),
//!   with and without its `GF1` filter, against the model;
//! - hostile page files: a flipped byte, with and without a recomputed
//!   checksum, is an error or a correct answer, never a panic.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use gluon_lab::page::{FilePages, Page, PageBuilder, PageSet};
use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::{Kind, MAX_SEQ, Seq, key_hash};

type Got = Option<(Seq, Kind, Vec<u8>)>;

fn levels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).unwrap())
        .collect()
}

/// key -> versions (seq descending).
type Model = BTreeMap<Vec<u8>, Vec<(Seq, Kind, Vec<u8>)>>;

fn model_get(m: &Model, key: &[u8], snap: Seq) -> Got {
    m.get(key)?
        .iter()
        .find(|v| v.0 <= snap)
        .map(|(s, k, v)| (*s, *k, v.clone()))
}

fn build(m: &Model) -> PageSet {
    let mut b = PageBuilder::new();
    for (k, vs) in m {
        for (s, kind, v) in vs {
            b.add(k, *s, *kind, v).unwrap();
        }
    }
    b.finish().unwrap()
}

fn put(m: &mut Model, rng: &mut SimRng, key: Vec<u8>, versions: u64) {
    let e = m.entry(key).or_default();
    if !e.is_empty() {
        return;
    }
    let mut s = 1 + rng.below(1 << 30);
    for _ in 0..versions {
        let kind = if rng.chance(1, 8) {
            Kind::Tombstone
        } else {
            Kind::Value
        };
        let v = if kind == Kind::Value {
            vec![rng.next_u64() as u8; 100]
        } else {
            Vec::new()
        };
        e.push((s, kind, v));
        s += 1 + rng.below(5);
    }
    e.reverse();
}

/// Probes: every key at three snapshots, plus neighbours.
fn probes(m: &Model) -> Vec<(Vec<u8>, Seq)> {
    let mut out = Vec::new();
    for (k, vs) in m {
        let newest = vs[0].0;
        let oldest = vs[vs.len() - 1].0;
        for s in [MAX_SEQ, newest - 1, oldest] {
            out.push((k.clone(), s));
        }
        let mut longer = k.clone();
        longer.push(0);
        out.push((longer, MAX_SEQ));
        if let Some((_, init)) = k.split_last() {
            out.push((init.to_vec(), MAX_SEQ));
        }
    }
    out.push((Vec::new(), MAX_SEQ));
    out.push((vec![0xFF; 40], MAX_SEQ));
    out
}

fn check(name: &str, m: &Model) -> PageSet {
    let set = build(m);
    for k in levels() {
        for (key, snap) in probes(m) {
            let got = set
                .get(&key, snap, k)
                .map(|f| (f.seq, f.kind, f.value.to_vec()));
            assert_eq!(
                got,
                model_get(m, &key, snap),
                "{name} [{}]: get({key:02x?}, {snap})",
                k.level()
            );
        }
    }
    set
}

#[test]
fn deep_fence_trees_match_model() {
    for seed in 0..3u64 {
        let mut rng = SimRng::new(seed ^ 0xDEE9);
        // Sequential 16-byte keys: one table-wide prefix, distinct heads.
        let mut m = Model::new();
        for i in 0..20_000u64 {
            let mut k = (2 * i).to_be_bytes().to_vec();
            k.extend([0u8; 8]);
            put(&mut m, &mut rng, k, 1);
        }
        let set = check(&format!("seed {seed} sequential"), &m);
        assert!(set.fences().depth() >= 3, "depth {}", set.fences().depth());

        // tenant:entity:id with two tenants: heads after the table prefix
        // collapse; node-local prefixes and ties must still route exactly.
        let mut m = Model::new();
        for _ in 0..12_000 {
            let k = format!(
                "tenant{:03}:entity{:05}:{:06}",
                rng.below(2),
                rng.below(400),
                rng.below(1_000_000)
            );
            let versions = if rng.chance(1, 50) { 30 } else { 1 };
            put(&mut m, &mut rng, k.into_bytes(), versions);
        }
        let set = check(&format!("seed {seed} tenant"), &m);
        assert!(set.fences().depth() >= 3, "depth {}", set.fences().depth());

        // Head ties everywhere: short keys over {00, 'a', FF}, zero-padded
        // heads equal for keys that differ only in length.
        let mut m = Model::new();
        for _ in 0..12_000 {
            let len = rng.below(12) as usize;
            let k: Vec<u8> = (0..len)
                .map(|_| [0x00, b'a', 0xFF][rng.below(3) as usize])
                .collect();
            let versions = if rng.chance(1, 20) { 40 } else { 1 };
            put(&mut m, &mut rng, k, versions);
        }
        check(&format!("seed {seed} ties"), &m);
    }
}

fn sim_fs() -> Arc<dyn Fs> {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new("d")).unwrap();
    fs
}

#[test]
fn file_pages_match_memory_pages() {
    let mut rng = SimRng::new(0xF11E);
    let mut m = Model::new();
    for _ in 0..8_000 {
        let k = format!(
            "tenant{:03}:entity{:05}:{:06}",
            rng.below(3),
            rng.below(300),
            rng.below(1_000_000)
        );
        let versions = if rng.chance(1, 40) { 60 } else { 1 };
        put(&mut m, &mut rng, k.into_bytes(), versions);
    }
    let set = check("file source", &m);
    let fs = sim_fs();
    let path = Path::new("d/pages");
    FilePages::write(&fs, path, &set).unwrap();
    let filtered = FilePages::open(&fs, path).unwrap();
    let unfiltered = FilePages::open_unfiltered(&fs, path).unwrap();
    assert!(filtered.filter_bytes() > 0);
    assert_eq!(unfiltered.filter_bytes(), 0);
    let mut frame = Page::boxed();
    for (name, fp) in [("filtered", &filtered), ("unfiltered", &unfiltered)] {
        assert_eq!(fp.len(), set.pages().len());
        for k in levels() {
            for (key, snap) in probes(&m) {
                assert_eq!(
                    fp.locate(&key, k),
                    set.locate(&key, k),
                    "locate({key:02x?})"
                );
                let got = fp
                    .get(&key, snap, k, &mut frame)
                    .unwrap()
                    .map(|f| (f.seq, f.kind, f.value.to_vec()));
                assert_eq!(
                    got,
                    model_get(&m, &key, snap),
                    "{name} file get({key:02x?}, {snap})"
                );
            }
        }
    }
}

/// A flipped byte in a page file: with the stored checksum, `open` fails;
/// with a recomputed checksum, `open` or the lookups may fail, or answer,
/// but nothing panics.
#[test]
fn hostile_page_files_never_panic() {
    let mut rng = SimRng::new(0xBAD);
    let mut m = Model::new();
    for i in 0..600u64 {
        let k = format!("key{:06}", i * 7).into_bytes();
        let versions = if i % 50 == 0 { 40 } else { 1 };
        put(&mut m, &mut rng, k, versions);
    }
    let set = build(&m);
    let fs = sim_fs();
    FilePages::write(&fs, Path::new("d/good"), &set).unwrap();
    let good = fs.read_all(Path::new("d/good")).unwrap();
    let pages = good.len() / 4096;
    let ps = probes(&m);
    let k = gluon_simd::kernels();
    let mut frame = Page::boxed();
    for case in 0..400u64 {
        let mut bytes = good.clone();
        let page = rng.below(pages as u64) as usize;
        let at = page * 4096 + rng.below(0xFF8) as usize;
        bytes[at] ^= 1 << rng.below(8);
        let resum = case % 4 != 0;
        if resum {
            let p = &mut bytes[page * 4096..(page + 1) * 4096];
            let sum = key_hash(&p[..0xFF8]);
            p[0xFF8..].copy_from_slice(&sum.to_le_bytes());
        }
        let path = format!("d/bad{case}");
        let mut f = fs.create(Path::new(&path)).unwrap();
        f.append(&bytes).unwrap();
        f.sync().unwrap();
        drop(f);
        match FilePages::open(&fs, Path::new(&path)) {
            Err(_) => {}
            Ok(fp) => {
                assert!(resum, "case {case}: a flipped byte passed the checksum");
                for (key, snap) in &ps {
                    let _ = fp.get(key, *snap, k, &mut frame);
                }
            }
        }
    }
}

#[test]
fn builder_rejects_bad_input() {
    let mut b = PageBuilder::new();
    assert!(b.add(&[0; 1025], 1, Kind::Value, b"").is_err());
    assert!(b.add(b"k", 1, Kind::Value, &[0; 2049]).is_err());
    assert!(b.add(b"k", MAX_SEQ + 1, Kind::Value, b"").is_err());
    b.add(b"k", 5, Kind::Value, b"v").unwrap();
    assert!(
        b.add(b"k", 5, Kind::Value, b"v").is_err(),
        "duplicate (key, seq)"
    );
    assert!(b.add(b"k", 6, Kind::Value, b"v").is_err(), "seq ascending");
    assert!(b.add(b"j", 1, Kind::Value, b"v").is_err(), "key descending");
    b.add(b"k", 4, Kind::Tombstone, b"").unwrap();
    assert!(PageBuilder::new().finish().is_err(), "empty builder");
    let set = b.finish().unwrap();
    assert_eq!(set.pages().len(), 1);
}
