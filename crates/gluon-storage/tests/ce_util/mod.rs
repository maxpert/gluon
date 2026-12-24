//! Shared support for the `ce_*` tests. Binaries that include this module also include `cc_util`,
//! `cd_util`, `verify_util` and `audit_util`.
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
//! compaction, and the tests read the table files back (`verify_util`'s
//! `TableInfo`, `Table2::iter`: kinds 2 and 5 lend their stored bytes and
//! dictionary slot).
//!
//! # Exact predictions ([`predict`])
//!
//! A table whose candidates (values above `min_value_bytes`) sum to less than 256 KiB gets slot 0
//! (`compress::train` keeps nothing under [`MIN_TRAIN_BYTES`]), and with no batch in skip mode
//! (every group with at least one value in 16 that packs) each value's stored form is a function of
//! the value alone: `ValueEncoder::pack(v, None, min_value_bytes)`, placed by its stored length.
//! Those tests compare every entry with that prediction, byte for byte. Tables with a dictionary
//! are checked by decoding with the table's own dictionary instead (the trained `EncoderDict`'s
//! index is not rebuilt from its bytes, so its stored bytes cannot be predicted from the bytes
//! alone).

#![allow(dead_code, unused_imports)]

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gluon_storage::compress::{Codec, MIN_TRAIN_BYTES, Packed, TableEncDict, ValueEncoder};
use gluon_storage::db::{Background, ValueLayout};
use gluon_storage::fs::{FileLock, Fs, ReadableFile, SimFs, SimRng, StdFs, WritableFile};
use gluon_storage::key::Seq;
use gluon_storage::page::{PAGE_SIZE, ValueKind};
use gluon_storage::table2::Table2;
use gluon_storage::{Db, Options, WriteBatch};

use crate::cc_util;
use crate::verify_util::{self, TableInfo};

/// The cutoff `C` (`inline_value_max`) of the `ce_*` stores: 1,024, the engine's default.
pub const C: u32 = 1_024;
/// `compression.min_value_bytes` of these stores (`cc_util::opts` sets it).
pub const MIN: usize = cc_util::MIN_VALUE;
/// The largest raw length a packed value may have (F6).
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

/// The `ce_*` store options on `layout`: `cc_util::opts` (an `Inline`
/// background, compactions only when asked, an 8 MiB memtable, no
/// `RESERVE`) with `inline_value_max` [`C`] and `codec`.
pub fn opts(layout: ValueLayout, codec: Codec) -> Options {
    let mut o = cc_util::opts(layout);
    o.inline_value_max = C;
    o.compression.codec = codec;
    o
}

/// The same options with compression on (simdlz at every level).
pub fn on(layout: ValueLayout) -> Options {
    opts(layout, Codec::Simdlz)
}

/// The same options with both codecs off.
pub fn off(layout: ValueLayout) -> Options {
    opts(layout, Codec::None)
}

pub fn layouts() -> [ValueLayout; 2] {
    [ValueLayout::Runs, cc_util::ilv4()]
}

pub fn lname(l: ValueLayout) -> String {
    match l {
        ValueLayout::Runs => "runs".to_owned(),
        ValueLayout::Interleaved { max_back } => format!("ilv{max_back}"),
    }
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

/// One entry of a table file as stored.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stored {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub kind: ValueKind,
    /// The value's bytes; a packed value's stored bytes (kinds 2 and 5).
    pub bytes: Vec<u8>,
    /// A packed value's dictionary slot (0 otherwise).
    pub dict: u16,
}

impl Stored {
    pub fn packed(&self) -> bool {
        matches!(self.kind, ValueKind::PackedValue | ValueKind::PackedRun)
    }
}

/// Every entry of table `t` (on `fs`), in internal order.
pub fn entries(fs: &Arc<dyn Fs>, t: &TableInfo, what: &str) -> Vec<Stored> {
    let table = Table2::open(fs, &t.path, t.pages(), t.identity())
        .unwrap_or_else(|e| panic!("{what}: open table {}: {e}", t.name));
    let mut out = Vec::new();
    let mut it = table.iter();
    while let Some(e) = it
        .next()
        .unwrap_or_else(|e| panic!("{what}: read table {}: {e}", t.name))
    {
        out.push(Stored {
            key: e.key.to_vec(),
            seq: e.seq,
            kind: e.kind,
            bytes: e.value.to_vec(),
            dict: e.dict,
        });
    }
    out
}

/// Table `t`'s dictionary of slot `slot` (1-based), from its directory.
pub fn dict_bytes(t: &TableInfo, slot: u16) -> Option<Vec<u8>> {
    let c = &t.footer.codec;
    let d = c.dicts.get(usize::from(slot).checked_sub(1)?)?;
    let at = (c.dict_first as usize + d.first as usize) * PAGE_SIZE;
    Some(t.bytes[at..at + d.len as usize].to_vec())
}

/// Decodes `s` (a packed entry of `t`) with `t`'s dictionary of its slot.
pub fn decode(t: &TableInfo, s: &Stored, what: &str) -> Vec<u8> {
    let d = if s.dict == 0 {
        None
    } else {
        Some(dict_bytes(t, s.dict).unwrap_or_else(|| {
            panic!(
                "{what}: table {}: slot {} past its directory",
                t.name, s.dict
            )
        }))
    };
    crate::cd_util::unpack(&s.bytes, d.as_deref()).unwrap_or_else(|e| {
        panic!(
            "{what}: table {}: the packed value of {} does not decode: {e}",
            t.name,
            cc_util::show(&s.key)
        )
    })
}

/// The value an entry holds (packed values decoded); `None` for a
/// tombstone.
pub fn value_of(t: &TableInfo, s: &Stored, what: &str) -> Option<Vec<u8>> {
    match s.kind {
        ValueKind::Tombstone => None,
        _ if s.packed() => Some(decode(t, s, what)),
        _ => Some(s.bytes.clone()),
    }
}

/// `(key, seq, value)` of every entry, packed values decoded: what an
/// uncompressed table of the same entries holds.
pub fn logical(
    fs: &Arc<dyn Fs>,
    t: &TableInfo,
    what: &str,
) -> Vec<(Vec<u8>, Seq, Option<Vec<u8>>)> {
    entries(fs, t, what)
        .iter()
        .map(|s| (s.key.clone(), s.seq, value_of(t, s, what)))
        .collect()
}

/// The expected kind and stored bytes of `v` written with no dictionary (or with `dict`), cutoff
/// `c`, `min` (above 65,536 B raw the large region, whatever the stored length; then by stored
/// length).
pub fn predict(v: &[u8], dict: Option<&TableEncDict>, min: usize, c: u32) -> (ValueKind, Vec<u8>) {
    if v.len() > MAX_RAW {
        return (ValueKind::Large, v.to_vec());
    }
    let mut enc = ValueEncoder::new().expect("encoder");
    let mut out = Vec::new();
    match enc.pack(v, dict, min, &mut out) {
        Packed::Stored(n) => {
            assert_eq!(n, out.len());
            let k = if n <= c as usize {
                ValueKind::PackedValue
            } else {
                ValueKind::PackedRun
            };
            (k, out)
        }
        Packed::Raw => {
            let k = if v.len() <= c as usize {
                ValueKind::Inline
            } else {
                ValueKind::Run
            };
            (k, v.to_vec())
        }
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

/// `codec_mask` bit 4 alone: some key page holds a packed value.
pub fn is_packed(t: &TableInfo) -> bool {
    t.footer.codec.codec_mask == 1 << 4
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
