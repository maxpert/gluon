//! Shared support for the `ce_*` tests. Binaries that include this module also include `cc_util`
//! and `verify_util`.
//!
//! # The interface under test
//!
//! ```text
//! gluon_storage::compress::CompressionOptions {
//!     codec: Codec,                           default Codec::Simdlz
//!     bottommost_codec: Option<Codec>,        default None (= codec)
//!     min_value_bytes: u32,                   default 128; 64..=65_536
//!     threads: u8,                            default 4; 1..=16
//! }
//! gluon_storage::compress::WriteMode { Off, Dictionaries, NoDictionary }
//! gluon_storage::compress::encode_worker_threads() -> usize
//! gluon_storage::Db::compression_mode() -> WriteMode
//! gluon_storage::budget::reserve_terms_no_dictionary(&Options) -> (u64, u64)
//! ```
//!
//! Everything else is observed through the engine: `Db` with
//! `Options::compression` set writes packed tables at flush and at every
//! compaction, and the tests read the table files back with a decoder of
//! their own (`verify_util`'s `TableInfo`). A table whose values above
//! `min_value_bytes` sum to less than 256 KiB gets no dictionary.

#![allow(dead_code, unused_imports)]

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gluon_storage::compress::{Codec, MIN_TRAIN_BYTES, Packed, ValueEncoder};
use gluon_storage::db::Background;
use gluon_storage::fs::{FileLock, Fs, ReadableFile, SimFs, SimRng, StdFs, WritableFile};
use gluon_storage::key::Seq;
use gluon_storage::page::PAGE_SIZE;
use gluon_storage::{Db, Options, WriteBatch};

use crate::cc_util;
use crate::verify_util::{self, TableInfo};

/// `compression.min_value_bytes` of these stores (`cc_util::opts` sets it).
pub const MIN: usize = cc_util::MIN_VALUE;
/// A length above that of a piece of a cut value.
pub const MAX_RAW: usize = 65_536;

/// Compressible JSON-ish text (`cc_util::text`).
pub fn text(r: &mut SimRng, n: usize) -> Vec<u8> {
    cc_util::text(r, n)
}

/// Incompressible bytes (`cc_util::noise`).
pub fn noise(r: &mut SimRng, n: usize) -> Vec<u8> {
    cc_util::noise(r, n)
}

/// `n` bytes at a compression ratio of about 1/3: a third noise, written
/// three times (the copies are matches).
pub fn third(r: &mut SimRng, n: usize) -> Vec<u8> {
    let u = noise(r, n.div_ceil(3));
    u.iter().copied().cycle().take(n).collect()
}

/// The `ce_*` store options: `cc_util::opts` (an `Inline`
/// background, compactions only when asked, an 8 MiB memtable, no
/// `RESERVE`) with `codec`.
pub fn opts(codec: Codec) -> Options {
    let mut o = cc_util::opts();
    o.compression.codec = codec;
    o
}

/// The same options with compression on (simdlz at every level).
pub fn on() -> Options {
    opts(Codec::Simdlz)
}

/// The same options with both codecs off.
pub fn off() -> Options {
    opts(Codec::None)
}

/// Key `i` of a `ce_*` store (16 B, ordered).
pub fn key(i: u64) -> Vec<u8> {
    format!("ce/key{i:010}").into_bytes()
}

/// Newest view: key → value (`None`: deleted).
pub type Model = BTreeMap<Vec<u8>, Option<Vec<u8>>>;

/// Writes `pairs` in batches of at most 1 MiB, synced.
pub fn put_all(db: &Db, pairs: &[(Vec<u8>, Vec<u8>)], what: &str) {
    let mut b = WriteBatch::new();
    let mut bytes = 0usize;
    for (k, v) in pairs {
        b.put(k, v);
        bytes += k.len() + v.len();
        if bytes >= 1 << 20 {
            db.write(&b, true)
                .unwrap_or_else(|e| panic!("{what}: write: {e}"));
            b = WriteBatch::new();
            bytes = 0;
        }
    }
    if !b.is_empty() {
        db.write(&b, true)
            .unwrap_or_else(|e| panic!("{what}: write: {e}"));
    }
}

/// Opens a store on `fs` at `verify_util::dir()`.
#[track_caller]
pub fn open(fs: &SimFs, o: &Options, what: &str) -> Db {
    Db::open(verify_util::arc(fs), verify_util::dir(), o.clone())
        .unwrap_or_else(|e| panic!("{what}: open: {e}"))
}

/// The store's tables (closed store), every level.
pub fn tables(fs: &SimFs) -> Vec<TableInfo> {
    verify_util::sim_tables(fs)
}

/// The bytes that `v` packs to by itself, without a dictionary, or its length.
pub fn packed_len(v: &[u8]) -> usize {
    let mut enc = ValueEncoder::new().expect("encoder");
    match enc.pack(v, None, MIN, &mut Vec::new()) {
        Packed::Stored(n) => n,
        Packed::Raw => v.len(),
    }
}

/// Whether `v` packs (with no dictionary).
pub fn packs(v: &[u8], min: usize) -> bool {
    let mut enc = ValueEncoder::new().expect("encoder");
    let mut out = Vec::new();
    matches!(enc.pack(v, None, min, &mut out), Packed::Stored(_))
}

/// The candidate bytes (values above `min`) of `pairs`.
pub fn candidate_bytes(pairs: &[(Vec<u8>, Vec<u8>)], min: usize) -> u64 {
    pairs
        .iter()
        .filter(|(_, v)| v.len() > min)
        .map(|(_, v)| v.len() as u64)
        .sum()
}

/// XXH3-64 of every table file of the store, by name.
///
/// Without [`without_form`]'s fields, which name the codec's options.
pub fn digests(fs: &SimFs) -> BTreeMap<String, u64> {
    tables(fs)
        .iter()
        .map(|t| (t.name.clone(), xxhash_rust::xxh3::xxh3_64(&without_form(t))))
        .collect()
}

/// The table's bytes as a writer that does not say how it wrote them gives
/// them: footer flag bits 2 (`FORM`) and 3 (`SETTLED`) and `form` cleared.
pub fn without_form(t: &TableInfo) -> Vec<u8> {
    let mut b = t.bytes.clone();
    let f = b.len() - PAGE_SIZE;
    b[f + 0x0C] &= !12;
    b[f + 0x980..f + 0x988].fill(0);
    verify_util::reseal(&mut b[f..], t.identity().seed());
    b
}

/// `codec_mask` bit 5 alone: some frame holds a packed value.
pub fn is_packed(t: &TableInfo) -> bool {
    t.footer.codec.codec_mask == 1 << 5
}

/// A one-line description of each table: level, name, pages, codec mask,
/// dictionaries.
pub fn describe(ts: &[TableInfo]) -> String {
    ts.iter()
        .map(|t| {
            format!(
                "L{} {} {} pages mask {:#b} dicts {}",
                t.level,
                t.name,
                t.pages(),
                t.footer.codec.codec_mask,
                t.footer.codec.dicts.len()
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// Seeds: `GLUON_CE_SEED` replays one; otherwise `0..GLUON_CE_SEEDS`
/// (default `default`). Every failure names its seed.
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_CE_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_CE_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

/// Runs `f` per seed; a failure names the seed and how to replay it.
pub fn for_each_seed(test: &str, default: u64, f: impl Fn(u64)) {
    for seed in seeds(default) {
        if let Err(p) = cc_util::no_panic(|| f(seed)) {
            panic!("{test}: seed {seed} failed (replay with GLUON_CE_SEED={seed}): {p}");
        }
    }
}

// ───────────────────────────── a deterministic StdFs ─────────────────────────────

/// `StdFs` with deterministic nonces (a counter through `SimRng`, as `SimFs` draws them), so two
/// stores that run the same script on real files under `Background::Threads` write the same table
/// identities, and so the same bytes. Not a `SimFs`: encode workers run on it.
#[derive(Debug)]
pub struct DetFs {
    inner: StdFs,
    nonces: AtomicU64,
}

impl DetFs {
    pub fn new() -> DetFs {
        DetFs {
            inner: StdFs,
            nonces: AtomicU64::new(0),
        }
    }
}

impl Fs for DetFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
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
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        let i = self.nonces.fetch_add(1, Ordering::Relaxed);
        SimRng::new(i).next_u64() | 1
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
}

/// A scratch directory under `TMPDIR` (the RAM disk), removed on drop.
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(test: &str) -> Scratch {
        let p = std::env::temp_dir().join(format!("gluon-ce-{}-{test}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        Scratch(p)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// XXH3-64 of every `.gtb` file under `dir`, by name.
pub fn std_digests(dir: &Path) -> BTreeMap<String, u64> {
    let mut out = BTreeMap::new();
    for e in std::fs::read_dir(dir).expect("read_dir") {
        let p = e.expect("entry").path();
        if p.extension().is_some_and(|x| x == "gtb") {
            let b = std::fs::read(&p).expect("read a table");
            out.insert(
                p.file_name().unwrap().to_string_lossy().into_owned(),
                xxhash_rust::xxh3::xxh3_64(&b),
            );
        }
    }
    out
}
