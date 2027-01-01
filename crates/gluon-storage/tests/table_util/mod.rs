//! Tables of frames made by the crate's builder from a sorted model, sealed pages that
//! a test has changed, and the reads that must refuse them or answer the model.

#![allow(dead_code, unused_imports)]

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub use gluon_storage::Error;
pub use gluon_storage::fs::{Fs, SimFs, SimRng};
pub use gluon_storage::key::{Kind, MAX_SEQ, Seq};
pub use gluon_storage::page::{ObjectIdentity, PAGE_SIZE, PageBuf};
pub use gluon_storage::table::{BuiltTable, Got, Reader, Table, TableBuilder, TableOptions};
pub use gluon_storage::table_base::footer::{Footer, FooterRd};
pub use gluon_storage::table_base::sink::MemSink;

/// The object every test builds unless it says otherwise: a non-zero
/// `store_uuid` and `origin_shard`, so the object seed covers all four
/// fields.
pub const ID: ObjectIdentity = ObjectIdentity {
    store_uuid: *b"gluon-tb-uuid-16",
    origin_shard: 7,
    object_id: 0x0123_4567_89AB_CDEF,
    nonce: 0x0F1E_2D3C_4B5A_6978,
};

// ───────────────────────────── model ─────────────────────────────

/// One key's versions, newest first.
pub type Versions = BTreeMap<Reverse<Seq>, (Kind, Vec<u8>)>;

/// The naive model: user key → versions.
#[derive(Debug, Default, Clone)]
pub struct Model(pub BTreeMap<Vec<u8>, Versions>);

/// One entry of the stream, in internal order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelEntry {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub kind: Kind,
    pub value: Vec<u8>,
    /// Same user key as the previous entry (`SAME_KEY`, object-wide).
    pub same_key: bool,
}

impl Model {
    pub fn put(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) {
        // Seq 0 is a stored seq (a version zeroed at the bottom); golden inputs
        // pass it explicitly.
        assert!(seq <= MAX_SEQ, "test bug: seq {seq}");
        assert!(key.len() <= 1024, "test bug: key of {} bytes", key.len());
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

    pub fn get(&self, key: &[u8], snapshot: Seq) -> Option<(Seq, Kind, Vec<u8>)> {
        self.0
            .get(key)?
            .range(Reverse(snapshot)..)
            .next()
            .map(|(Reverse(s), (k, v))| (*s, *k, v.clone()))
    }

    pub fn entries(&self) -> Vec<ModelEntry> {
        let mut out = Vec::new();
        for (k, vs) in &self.0 {
            for (i, (Reverse(s), (kind, v))) in vs.iter().enumerate() {
                out.push(ModelEntry {
                    key: k.clone(),
                    seq: *s,
                    kind: *kind,
                    value: v.clone(),
                    same_key: i > 0,
                });
            }
        }
        out
    }

    pub fn len(&self) -> usize {
        self.0.values().map(|v| v.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// The key shapes the tests build tables from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// 1: random 16 B.
    Random16,
    /// 2: big-endian `2(1000 + i)`, then 8 zero bytes.
    Sequential,
    /// 3: `tenantTTT:entityEEEEE:IIIIIIII`, 30 B.
    TenantEntityId,
}

pub const SHAPES: [Shape; 3] = [Shape::Random16, Shape::Sequential, Shape::TenantEntityId];

pub fn random_bytes(rng: &mut SimRng, n: usize) -> Vec<u8> {
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

pub fn shape_key(shape: Shape, rng: &mut SimRng, i: u64) -> Vec<u8> {
    match shape {
        Shape::Random16 => {
            let mut k = random_bytes(rng, 16);
            match rng.below(50) {
                0 => k = vec![0xFF; 16],
                1 => k[..4].fill(0xFF),
                2 => k[..4].fill(0x00),
                _ => {}
            }
            k
        }
        Shape::Sequential => {
            let mut k = (2 * (1000 + i)).to_be_bytes().to_vec();
            k.extend([0u8; 8]);
            k
        }
        Shape::TenantEntityId => format!(
            "tenant{:03}:entity{:05}:{:08}",
            rng.below(4),
            rng.below(40),
            rng.below(16)
        )
        .into_bytes(),
    }
}

/// Value bytes that differ per call, so a value read from the wrong place
/// does not compare equal by accident.
pub fn value_bytes(rng: &mut SimRng, len: usize) -> Vec<u8> {
    let mut x = rng.next_u64();
    let mut v = Vec::with_capacity(len + 8);
    while v.len() < len {
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        v.extend_from_slice(&x.to_le_bytes());
    }
    v.truncate(len);
    v
}

/// A value length weighted to page boundaries and other edges.
pub fn value_len(rng: &mut SimRng) -> usize {
    let edges = [
        // Repeats keep the weights, and so what a seed draws.
        0usize, 1, 0, 0, 1, 0, 1, 2048, 2049, 4095, 4096, 4097, 65_535, 65_536,
    ];
    match rng.below(100) {
        0..=14 => rng.below(17) as usize,
        15..=39 => edges[rng.below(edges.len() as u64) as usize],
        40..=69 => 17 + rng.below(2048 - 16) as usize,
        70..=91 => 2049 + rng.below(16_384 - 2048) as usize,
        92..=96 => 16_385 + rng.below(65_536 - 16_384) as usize,
        _ => rng.below(300) as usize,
    }
}

/// `keys` keys of `shape`, each with 1 version (70%), 2 to 4 (22%) or 10 to
/// 30 (8%); 10% tombstones; lengths from [`value_len`].
pub fn random_model(seed: u64, shape: Shape, keys: u64) -> Model {
    let mut rng = SimRng::new(seed ^ 0x5EED_0034);
    let mut m = Model::default();
    let mut next_seq: Seq = 1 + rng.below(1 << 20);
    let mut i = 0u64;
    while (m.0.len() as u64) < keys {
        let key = shape_key(shape, &mut rng, i);
        i += 1;
        if m.0.contains_key(&key) {
            continue;
        }
        let versions = match rng.below(100) {
            0..=69 => 1,
            70..=91 => 2 + rng.below(3),
            _ => 10 + rng.below(21),
        };
        for _ in 0..versions {
            next_seq += 1 + rng.below(3);
            if rng.chance(1, 10) {
                m.put(&key, next_seq, Kind::Tombstone, &[]);
            } else {
                let len = value_len(&mut rng);
                let v = value_bytes(&mut rng, len);
                m.put(&key, next_seq, Kind::Value, &v);
            }
        }
    }
    m
}

// ───────────────────────────── bytes ─────────────────────────────

pub fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

pub fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

pub fn le64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

pub fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

pub fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

pub fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

// ───────────────────────────── pages ─────────────────────────────

/// The seed of the checksums of the object `id`.
pub fn seed_of(id: &ObjectIdentity) -> u64 {
    let mut b = Vec::with_capacity(36);
    b.extend_from_slice(&id.store_uuid);
    b.extend_from_slice(&id.origin_shard.to_le_bytes());
    b.extend_from_slice(&id.object_id.to_le_bytes());
    b.extend_from_slice(&id.nonce.to_le_bytes());
    xxhash_rust::xxh3::xxh3_64_with_seed(&b, u64::from_le_bytes(*b"GLNFILE-"))
}

/// Writes the checksum of the page `b` again after a change.
pub fn reseal(b: &mut PageBuf, seed: u64) {
    let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&b[..0xFF8], seed);
    put64(b, 0xFF8, sum);
}

/// Writes the common trailer and seals the page under `id`'s seed.
pub fn seal_page(b: &mut PageBuf, id: &ObjectIdentity, page_no: u32, page_type: u8) {
    put64(b, 0xFE8, id.object_id);
    put32(b, 0xFF0, page_no);
    b[0xFF4] = page_type;
    b[0xFF5] = 0;
    put16(b, 0xFF6, 0);
    reseal(b, seed_of(id));
}

/// A file system that holds a table file with these pages, and its path.
pub fn fs_with(pages: &[PageBuf], id: &ObjectIdentity) -> (Arc<dyn Fs>, PathBuf) {
    let fs = SimFs::new();
    let dir = Path::new("db");
    fs.create_dir_all(dir).unwrap();
    let path = dir.join(format!("{:016x}.gtb", id.object_id));
    let mut f = fs.create(&path).unwrap();
    f.append(pages.as_flattened()).unwrap();
    f.sync().unwrap();
    drop(f);
    (Arc::new(fs), path)
}

// ───────────────────────────── reads ─────────────────────────────

pub fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = e.downcast_ref::<String>() {
        return s.clone();
    }
    e.downcast_ref::<&str>().map_or("a panic", |s| s).to_owned()
}

/// Runs `f`, turning a panic into an error message.
pub fn no_panic<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|e| panic_text(e.as_ref()))
}

/// Opens the table `id` with these pages.
pub fn open_pages(pages: &[PageBuf], id: &ObjectIdentity) -> Result<Table, Error> {
    let (fs, path) = fs_with(pages, id);
    Table::open(fs.open(&path)?, pages.len() as u32, id)
}

/// Every version of every key of `model`, and just below each. A wrong answer is a
/// panic; the first error comes back after all reads.
pub fn read_model(t: &Table, model: &Model) -> Result<(), Error> {
    let (mut r, mut out) = (Reader::default(), Vec::new());
    let mut first = Ok(());
    for e in model.entries() {
        for snapshot in [MAX_SEQ, e.seq, e.seq.saturating_sub(1)] {
            out.clear();
            let want = model.get(&e.key, snapshot);
            match t.get(&e.key, snapshot, &mut r, &mut out) {
                Ok(got) => {
                    let same = match (&got, &want) {
                        (Got::Absent, None) => true,
                        (Got::Tombstone { seq }, Some((s, Kind::Tombstone, _))) => seq == s,
                        (Got::Value { seq, len }, Some((s, Kind::Value, v))) => {
                            seq == s && *len == v.len() && out == *v
                        }
                        _ => false,
                    };
                    assert!(same, "wrong answer for {:?} at {snapshot}: {got:?}", e.key);
                }
                Err(e) if first.is_ok() => first = Err(e),
                Err(_) => {}
            }
        }
    }
    first
}

/// Opens the pages as the table `id` and reads `model` from it.
pub fn read_everything(pages: &[PageBuf], id: &ObjectIdentity, model: &Model) -> Result<(), Error> {
    read_model(&open_pages(pages, id)?, model)
}

/// Reading the pages, made from `model`'s table, is `Corruption`: never a
/// panic, a wrong answer or a success.
#[track_caller]
pub fn assert_hostile(pages: &[PageBuf], id: &ObjectIdentity, model: &Model, what: &str) {
    match no_panic(|| read_everything(pages, id, model)) {
        Err(p) => panic!("{what}: panicked: {p}"),
        Ok(Err(Error::Corruption(_))) => {}
        Ok(Err(e)) => panic!("{what}: not Corruption: {e}"),
        Ok(Ok(())) => panic!("{what}: the hostile table was accepted"),
    }
}
