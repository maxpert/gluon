//! Added by the implementer (not part of the red commit): the one-file
//! flush (`flush_many`) and its reader (`read_runs`).
//!
//! - Round trip against a `BTreeMap` model: seeded puts and deletes, runs
//!   flushed several at a time into one file each, then every file read
//!   back; point reads over the read-back runs (newest first) equal the
//!   model, and every run's bytes and entries equal the original's.
//! - Durability steps: one create, one sync, one `sync_dir` per flush.
//! - Corruption: any flipped byte or truncation is an error, not a panic.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gluon_lab::ingest::{
    FrozenRun, Ingest, Lookup, MAX_VALUE_LEN, SealSort, flush_many, read_runs,
};
use gluon_simd::SimdLevel;
use gluon_storage::fs::{Fs, ReadableFile, SimFs, SimRng, WritableFile};

fn key(rng: &mut SimRng, shape: u64) -> Vec<u8> {
    match shape {
        0 => (0..16).map(|_| rng.next_u64() as u8).collect(),
        1 => format!(
            "tenant-{:04}:entity-customer-orders:id-{:010}",
            rng.below(4),
            rng.below(400)
        )
        .into_bytes(),
        _ => (0..rng.below(9))
            .map(|_| [0x00, 0x7F, 0xFF, b'a'][rng.below(4) as usize])
            .collect(),
    }
}

/// The newest version over `runs`, newest first.
fn lookup<'a>(runs: &[&'a FrozenRun], k: &[u8]) -> Option<Lookup<'a>> {
    runs.iter().find_map(|r| r.get(k))
}

#[test]
fn one_file_flush_round_trips_against_the_model() {
    for seed in 0..12u64 {
        let shape = seed % 3;
        let mut rng = SimRng::new(seed ^ 0xF1_u64);
        let pool: Vec<Vec<u8>> = (0..300).map(|_| key(&mut rng, shape)).collect();
        let sort = if seed % 2 == 0 {
            SealSort::Simd(SimdLevel::detect())
        } else {
            SealSort::Scalar
        };
        let mut ing = Ingest::new([8 << 10, 32 << 10][(seed % 2) as usize], sort);
        let mut model: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
        let fs = SimFs::new();
        fs.create_dir_all(Path::new("/f")).unwrap();
        let mut files: Vec<PathBuf> = Vec::new();
        // Copies of every flushed run's bytes, in flush order, to compare.
        let mut originals: Vec<(u64, Vec<u8>)> = Vec::new();
        for step in 0..3000 {
            let k = &pool[rng.below(pool.len() as u64) as usize];
            if rng.chance(1, 5) {
                ing.delete(k).unwrap();
                model.remove(k);
            } else {
                let len = if shape == 2 {
                    rng.below(MAX_VALUE_LEN as u64 + 1) as usize
                } else {
                    rng.below(120) as usize
                };
                let v: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
                ing.put(k, &v).unwrap();
                model.insert(k.clone(), v);
            }
            if rng.chance(1, 400) || step == 2999 {
                ing.seal();
                let runs = ing.take_frozen();
                let p = PathBuf::from(format!("/f/{:04}.runs", files.len()));
                flush_many(&runs, &fs, &p).unwrap();
                originals.extend(runs.iter().map(|r| (r.object_id(), r.bytes().to_vec())));
                files.push(p);
            }
        }
        assert!(ing.active().is_empty() && ing.frozen().is_empty());
        let mut back: Vec<FrozenRun> = Vec::new();
        for p in &files {
            back.extend(read_runs(&fs, p).unwrap());
        }
        assert_eq!(back.len(), originals.len(), "seed {seed}");
        assert!(originals.len() > 3, "seed {seed}: want several runs");
        for (r, (id, bytes)) in back.iter().zip(&originals) {
            assert_eq!(r.object_id(), *id, "seed {seed}");
            assert!(r.bytes() == &bytes[..], "seed {seed}: run {id} bytes");
            let entries: Vec<_> = r.iter().collect();
            assert_eq!(entries.len(), r.len(), "seed {seed}");
            assert!(
                entries
                    .windows(2)
                    .all(|w| w[0].key < w[1].key || (w[0].key == w[1].key && w[0].seq > w[1].seq)),
                "seed {seed}: run {id} order"
            );
        }
        let newest_first: Vec<&FrozenRun> = back.iter().rev().collect();
        for k in &pool {
            let got = match lookup(&newest_first, k) {
                Some(Lookup::Value(v)) => Some(v),
                Some(Lookup::Deleted) | None => None,
            };
            assert_eq!(
                got,
                model.get(k).map(Vec::as_slice),
                "seed {seed}: key {k:02x?}"
            );
        }
    }
}

#[derive(Debug, Default)]
struct Counts {
    creates: AtomicU64,
    syncs: AtomicU64,
    dir_syncs: AtomicU64,
}

#[derive(Debug)]
struct CountingFs {
    inner: SimFs,
    counts: Arc<Counts>,
}

#[derive(Debug)]
struct CountingFile {
    inner: Box<dyn WritableFile>,
    counts: Arc<Counts>,
}

impl WritableFile for CountingFile {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.inner.append(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        self.counts.syncs.fetch_add(1, Ordering::Relaxed);
        self.inner.sync()
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for CountingFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.counts.creates.fetch_add(1, Ordering::Relaxed);
        Ok(Box::new(CountingFile {
            inner: self.inner.create(path)?,
            counts: Arc::clone(&self.counts),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.counts.dir_syncs.fetch_add(1, Ordering::Relaxed);
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.counts.syncs.fetch_add(1, Ordering::Relaxed);
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

fn sample_runs() -> Vec<FrozenRun> {
    let mut ing = Ingest::new(16 << 10, SealSort::Scalar);
    for i in 0..600u64 {
        let k = format!("tenant-0001:entity-customer-orders:id-{:010}", i * 7 % 600);
        if i % 9 == 0 {
            ing.delete(k.as_bytes()).unwrap();
        } else {
            ing.put(k.as_bytes(), &[i as u8; 60]).unwrap();
        }
    }
    ing.seal();
    ing.take_frozen()
}

#[test]
fn one_file_flush_syncs_the_file_once_and_the_directory_once() {
    let runs = sample_runs();
    assert!(runs.len() >= 3, "{} runs", runs.len());
    let fs = CountingFs {
        inner: SimFs::new(),
        counts: Arc::default(),
    };
    fs.create_dir_all(Path::new("/d")).unwrap();
    let p = Path::new("/d/1.runs");
    flush_many(&runs, &fs, p).unwrap();
    let c = &fs.counts;
    assert_eq!(c.creates.load(Ordering::Relaxed), 1);
    assert_eq!(c.syncs.load(Ordering::Relaxed), 1);
    assert_eq!(c.dir_syncs.load(Ordering::Relaxed), 1);
    let pages: usize = runs.iter().map(FrozenRun::page_count).sum();
    let len = fs.inner.read_all(p).unwrap().len();
    assert_eq!(len, pages * 4096 + 16 * runs.len() + 16);
}

#[test]
fn every_flipped_byte_and_truncation_is_an_error() {
    let runs = sample_runs();
    let fs = SimFs::new();
    fs.create_dir_all(Path::new("/d")).unwrap();
    flush_many(&runs, &fs, Path::new("/d/good.runs")).unwrap();
    let good = fs.read_all(Path::new("/d/good.runs")).unwrap();
    assert_eq!(
        read_runs(&fs, Path::new("/d/good.runs")).unwrap().len(),
        runs.len()
    );
    let write = |name: &str, bytes: &[u8]| {
        let p = PathBuf::from(format!("/d/{name}"));
        let mut f = fs.create(&p).unwrap();
        f.append(bytes).unwrap();
        f.sync().unwrap();
        p
    };
    // Every byte of the directory and footer, and a spread of page bytes.
    let tail_start = good.len() - 16 * runs.len() - 16;
    let positions: Vec<usize> = (0..tail_start)
        .step_by(61)
        .chain(tail_start..good.len())
        .collect();
    for (i, &pos) in positions.iter().enumerate() {
        for mask in [0x01u8, 0x80] {
            let mut bad = good.clone();
            bad[pos] ^= mask;
            let p = write(&format!("flip-{i}-{mask}.runs"), &bad);
            assert!(
                read_runs(&fs, &p).is_err(),
                "flip of byte {pos} (mask {mask:#x}) was accepted"
            );
        }
    }
    for cut in [
        0,
        1,
        15,
        16,
        17,
        4095,
        4096,
        good.len() - 17,
        good.len() - 1,
    ] {
        let p = write(&format!("cut-{cut}.runs"), &good[..cut]);
        assert!(
            read_runs(&fs, &p).is_err(),
            "truncation to {cut} was accepted"
        );
    }
}
