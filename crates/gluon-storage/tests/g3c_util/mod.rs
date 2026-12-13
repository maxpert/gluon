//! Slice 040 (G3c, the engine switches to table v2): shared helpers for
//! `tests/g3c_*.rs`.
//!
//! - **Is the store on table v2?** [`assert_store_v2`] recovers the
//!   manifest (`manifest::recover`, read-only), and for every live table
//!   checks that its file is whole 4 KiB pages, that its last page starts
//!   with the v2 footer magic `GLUONTB2`, and that `Table2::open` accepts
//!   it under the identity the manifest records for it (slice 039: the
//!   file number, the store uuid and shard, and the table's nonce). A v1
//!   table fails the first or second check, with a message that says so.
//! - [`IoFs`]: a wrapper `Fs` that counts every read (`read_exact_at` and
//!   `read_block`) of every file opened through it, for "a warm cached
//!   `get` reads nothing".
//! - A `BTreeMap` model and its checks through `get`, `multi_get`,
//!   `scan`, `get_at` and `scan_at`; seeds; deterministic values.
//!
//! Nothing here uses the `Options` fields slice 040 adds, so every target
//! that includes this module compiles before they exist.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::io;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, WritableFile};
use gluon_storage::manifest::{TableMeta, recover};
use gluon_storage::table2::{FOOTER_MAGIC, ObjectIdentity, PAGE_SIZE, Table2};
use gluon_storage::{Db, Snapshot};

/// The store directory of every g3c test.
pub const DIR: &str = "/db";

pub type Model = BTreeMap<Vec<u8>, Vec<u8>>;

pub fn dir() -> &'static Path {
    Path::new(DIR)
}

/// The value lengths acceptance 1 names: empty, inline at every `C` but 0
/// (100), inline only at `C = 2048` (600), a run value at every `C`
/// (5,000) and a large value (70,000 > `RUN_VALUE_MAX`).
pub const VALUE_LENS: [usize; 5] = [0, 100, 600, 5_000, 70_000];

// ---------------------------------------------------------------------------
// Seeds

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

/// `replay` (one seed) if set, else `0..count` with `count` from the
/// variable `count_var`, default `default`.
pub fn seeds(count_var: &str, replay: &str, default: u64) -> Vec<u64> {
    if let Some(s) = env_u64(replay) {
        return vec![s];
    }
    (0..env_u64(count_var).unwrap_or(default)).collect()
}

/// A usize knob from the environment.
pub fn env_usize(name: &str, default: usize) -> usize {
    env_u64(name).map_or(default, |v| v as usize)
}

// ---------------------------------------------------------------------------
// Values and keys

/// A `len`-byte value that names its key and `tag` (a step number), so a
/// stale or misplaced value is told apart; bytes past the header follow a
/// pattern of `tag`, so a value cut or spliced at a page boundary differs.
pub fn value(key: &[u8], tag: u64, len: usize) -> Vec<u8> {
    let mut v = format!("{tag}:{}:", show(key)).into_bytes();
    let mut x = tag.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    while v.len() < len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v.push((x >> 32) as u8);
    }
    v.truncate(len);
    v
}

/// A short printable form of a key for messages.
pub fn show(k: &[u8]) -> String {
    let s: String = k
        .iter()
        .take(24)
        .map(|&b| {
            if b.is_ascii_graphic() {
                (b as char).to_string()
            } else {
                format!("\\x{b:02x}")
            }
        })
        .collect();
    if k.len() > 24 {
        format!("{s}..({} B)", k.len())
    } else {
        s
    }
}

/// `n` ordinary keys plus the edge keys: the empty key, keys of `FF`
/// bytes (1, 2, 8 and 1,024 bytes, the longest allowed) and two more
/// 1,024-byte keys.
pub fn universe(n: usize) -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = (0..n).map(|i| format!("k{i:05}").into_bytes()).collect();
    u.push(Vec::new());
    for len in [1, 2, 8, 1024] {
        u.push(vec![0xFF; len]);
    }
    for c in *b"LM" {
        let mut k = b"long-".to_vec();
        k.resize(1024, c);
        u.push(k);
    }
    u.sort();
    u.dedup();
    u
}

// ---------------------------------------------------------------------------
// Table v2 checks

/// Every live table of the store at `DIR` on `fs`, with its level, as the
/// manifest records it.
pub fn live_tables(fs: &Arc<dyn Fs>) -> Result<Vec<(usize, TableMeta)>, String> {
    live_tables_in(fs, dir())
}

/// [`live_tables`] of the store at `dir`.
pub fn live_tables_in(fs: &Arc<dyn Fs>, dir: &Path) -> Result<Vec<(usize, TableMeta)>, String> {
    let v = recover(fs, dir).map_err(|e| format!("recover the manifest: {e}"))?;
    Ok(v.levels
        .into_iter()
        .enumerate()
        .flat_map(|(l, ts)| ts.into_iter().map(move |m| (l, m)))
        .collect())
}

/// The path of table `number`.
pub fn table_path(number: u64) -> PathBuf {
    table_path_in(dir(), number)
}

/// The path of table `number` in `dir`.
pub fn table_path_in(dir: &Path, number: u64) -> PathBuf {
    dir.join(format!("{number:016x}.gtb"))
}

/// The identity a table v2 of the store is bound to (slice 040: the file
/// number, the store uuid and shard, and the table's nonce, slice 039).
pub fn identity(m: &TableMeta) -> ObjectIdentity {
    ObjectIdentity {
        store_uuid: m.store_uuid,
        origin_shard: m.origin_shard,
        object_id: m.number,
        nonce: m.nonce,
    }
}

/// The footer page of the table file at `path`: its last 4,096 bytes.
pub fn footer_page(fs: &Arc<dyn Fs>, path: &Path) -> Result<[u8; PAGE_SIZE], String> {
    let f = fs.open(path).map_err(|e| format!("open: {e}"))?;
    let len = f.len();
    if len < PAGE_SIZE as u64 {
        return Err(format!("{len} bytes: shorter than one 4 KiB page"));
    }
    let mut p = [0u8; PAGE_SIZE];
    f.read_exact_at(len - PAGE_SIZE as u64, &mut p)
        .map_err(|e| format!("read the last page: {e}"))?;
    Ok(p)
}

/// Opens table `m` as a table v2, after checking that its file is whole
/// pages, as many as the manifest records, and that its last page carries
/// the v2 footer magic.
pub fn open_v2(fs: &Arc<dyn Fs>, m: &TableMeta) -> Result<Table2, String> {
    open_v2_in(fs, dir(), m)
}

/// [`open_v2`] of a table of the store at `dir`.
pub fn open_v2_in(fs: &Arc<dyn Fs>, dir: &Path, m: &TableMeta) -> Result<Table2, String> {
    let path = table_path_in(dir, m.number);
    let len = fs
        .open(&path)
        .map_err(|e| format!("table {}: open: {e}", m.number))?
        .len();
    let page =
        footer_page(fs, &path).map_err(|e| format!("table {} is not table v2: {e}", m.number))?;
    if page[..8] != FOOTER_MAGIC {
        return Err(format!(
            "table {} ({len} B) is not table v2: its last page starts {:02x?}, not the \
             footer magic {:?}",
            m.number,
            &page[..8],
            String::from_utf8_lossy(&FOOTER_MAGIC)
        ));
    }
    if len % PAGE_SIZE as u64 != 0 {
        return Err(format!(
            "table {}: {len} bytes is not whole 4 KiB pages",
            m.number
        ));
    }
    if m.size != len {
        return Err(format!(
            "table {}: the manifest records {} bytes, the file holds {len}",
            m.number, m.size
        ));
    }
    let pages = u32::try_from(len / PAGE_SIZE as u64)
        .map_err(|_| format!("table {}: more than 2^32 pages", m.number))?;
    Table2::open(fs, &path, pages, identity(m))
        .map_err(|e| format!("table {}: Table2::open: {e}", m.number))
}

/// One live table, open as a table v2.
pub struct LiveTable {
    pub level: usize,
    pub meta: TableMeta,
    pub table: Table2,
}

/// Every live table of the store is a table v2 (see the module docs);
/// returns them, L0 newest first, then by level. Panics naming `ctx` and
/// the first table that is not.
pub fn assert_store_v2(fs: &Arc<dyn Fs>, ctx: &str) -> Vec<LiveTable> {
    assert_store_v2_in(fs, dir(), ctx)
}

/// [`assert_store_v2`] of the store at `dir`.
pub fn assert_store_v2_in(fs: &Arc<dyn Fs>, dir: &Path, ctx: &str) -> Vec<LiveTable> {
    let live = live_tables_in(fs, dir).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    live.into_iter()
        .map(|(level, meta)| {
            let table =
                open_v2_in(fs, dir, &meta).unwrap_or_else(|e| panic!("{ctx}: L{level}: {e}"));
            LiveTable { level, meta, table }
        })
        .collect()
}

/// Every live table is a table v2 whose footer records `C = c` (and
/// `O = o` when given).
pub fn assert_store_v2_at(fs: &Arc<dyn Fs>, c: u16, o: Option<u16>, ctx: &str) -> Vec<LiveTable> {
    let ts = assert_store_v2(fs, ctx);
    for t in &ts {
        let f = t.table.footer();
        assert_eq!(
            f.inline_max, c,
            "{ctx}: table {} (L{}) was written at C {}, not {c}",
            t.meta.number, t.level, f.inline_max
        );
        if let Some(o) = o {
            assert_eq!(
                f.old_inline_max, o,
                "{ctx}: table {} (L{}) was written at O {}, not {o}",
                t.meta.number, t.level, f.old_inline_max
            );
        }
    }
    ts
}

// ---------------------------------------------------------------------------
// The model and its checks

/// The model's answer to `scan(start, end, limit)`.
pub fn model_scan(
    m: &Model,
    start: &[u8],
    end: Option<&[u8]>,
    limit: usize,
) -> Vec<(Vec<u8>, Vec<u8>)> {
    if end.is_some_and(|e| start >= e) {
        return Vec::new();
    }
    let hi = end.map_or(Bound::Unbounded, Bound::Excluded);
    m.range::<[u8], _>((Bound::Included(start), hi))
        .take(limit)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

fn short(v: &Option<Vec<u8>>) -> String {
    match v {
        None => "None".into(),
        Some(v) => format!("Some({} B, {:?}..)", v.len(), show(&v[..v.len().min(24)])),
    }
}

/// `get` of every key of `keys` equals the model.
pub fn check_gets(db: &Db, m: &Model, keys: &[Vec<u8>], ctx: &str) {
    for k in keys {
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
        let want = m.get(k).cloned();
        assert!(
            got == want,
            "{ctx}: get {}: got {}, want {}",
            show(k),
            short(&got),
            short(&want)
        );
    }
}

/// `get_at` of every key of `keys` at `snap` equals the model `m`.
pub fn check_gets_at(db: &Db, snap: &Snapshot, m: &Model, keys: &[Vec<u8>], ctx: &str) {
    for k in keys {
        let got = db
            .get_at(snap, k)
            .unwrap_or_else(|e| panic!("{ctx}: get_at {}: {e}", show(k)));
        let want = m.get(k).cloned();
        assert!(
            got == want,
            "{ctx}: get_at seq {} {}: got {}, want {}",
            snap.seq(),
            show(k),
            short(&got),
            short(&want)
        );
    }
}

/// `multi_get(keys)` equals the model, key by key.
pub fn check_multi_get(db: &Db, m: &Model, keys: &[Vec<u8>], ctx: &str) {
    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let got = db
        .multi_get(&refs)
        .unwrap_or_else(|e| panic!("{ctx}: multi_get of {} keys: {e}", keys.len()));
    assert_eq!(got.len(), keys.len(), "{ctx}: multi_get result length");
    for (i, k) in keys.iter().enumerate() {
        let want = m.get(k).cloned();
        assert!(
            got[i] == want,
            "{ctx}: multi_get [{i}] {}: got {}, want {}",
            show(k),
            short(&got[i]),
            short(&want)
        );
    }
}

fn first_diff(got: &[(Vec<u8>, Vec<u8>)], want: &[(Vec<u8>, Vec<u8>)]) -> String {
    let i = got
        .iter()
        .zip(want)
        .position(|(a, b)| a != b)
        .unwrap_or(got.len().min(want.len()));
    let g = got
        .get(i)
        .map(|(k, v)| format!("{} = {} B", show(k), v.len()));
    let w = want
        .get(i)
        .map(|(k, v)| format!("{} = {} B", show(k), v.len()));
    format!(
        "{} pairs, want {}; first difference at {i}: got {g:?}, want {w:?}",
        got.len(),
        want.len()
    )
}

/// `scan(start, end, limit)` equals the model.
pub fn check_scan(db: &Db, m: &Model, start: &[u8], end: Option<&[u8]>, limit: usize, ctx: &str) {
    let got = db
        .scan(start, end, limit)
        .unwrap_or_else(|e| panic!("{ctx}: scan from {}: {e}", show(start)));
    let want = model_scan(m, start, end, limit);
    assert!(
        got == want,
        "{ctx}: scan [{}, {:?}) limit {limit}: {}",
        show(start),
        end.map(show),
        first_diff(&got, &want)
    );
}

/// `scan_at(snap, start, end, limit)` equals the model `m`.
pub fn check_scan_at(
    db: &Db,
    snap: &Snapshot,
    m: &Model,
    start: &[u8],
    end: Option<&[u8]>,
    limit: usize,
    ctx: &str,
) {
    let got = db
        .scan_at(snap, start, end, limit)
        .unwrap_or_else(|e| panic!("{ctx}: scan_at from {}: {e}", show(start)));
    let want = model_scan(m, start, end, limit);
    assert!(
        got == want,
        "{ctx}: scan_at seq {} [{}, {:?}) limit {limit}: {}",
        snap.seq(),
        show(start),
        end.map(show),
        first_diff(&got, &want)
    );
}

/// Every read path over every key of `keys` and a full scan.
pub fn check_all(db: &Db, m: &Model, keys: &[Vec<u8>], ctx: &str) {
    check_gets(db, m, keys, ctx);
    check_multi_get(db, m, keys, ctx);
    check_scan(db, m, b"", None, usize::MAX, ctx);
}

// ---------------------------------------------------------------------------
// IoFs: counts reads

/// A wrapper `Fs` that counts every `read_exact_at` and `read_block` of the
/// files opened through it, and forwards everything else.
#[derive(Debug, Clone)]
pub struct IoFs {
    pub inner: Arc<dyn Fs>,
    pub reads: Arc<AtomicU64>,
    /// When set ([`IoFs::logging`]), every read of a table file (`*.gtb`)
    /// as `(offset, len, read_block)`. Off by default: logging allocates,
    /// and allocation-counting tests share this wrapper.
    pub log: Option<Arc<Mutex<Vec<TableRead>>>>,
}

/// One read of a table file through an [`IoFs`] that logs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableRead {
    pub offset: u64,
    pub len: u64,
    /// `read_block` (else `read_exact_at`).
    pub block: bool,
}

impl IoFs {
    pub fn over(inner: Arc<dyn Fs>) -> IoFs {
        IoFs {
            inner,
            reads: Arc::new(AtomicU64::new(0)),
            log: None,
        }
    }

    /// [`IoFs::over`], also logging every table read.
    pub fn logging(inner: Arc<dyn Fs>) -> IoFs {
        IoFs {
            log: Some(Arc::new(Mutex::new(Vec::new()))),
            ..IoFs::over(inner)
        }
    }

    /// The table reads logged so far, emptying the log.
    pub fn take_log(&self) -> Vec<TableRead> {
        let log = self.log.as_ref().expect("an IoFs made by IoFs::logging");
        std::mem::take(&mut *log.lock().unwrap())
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }

    pub fn reads(&self) -> u64 {
        self.reads.load(Ordering::SeqCst)
    }
}

#[derive(Debug)]
struct IoReader {
    inner: Arc<dyn ReadableFile>,
    reads: Arc<AtomicU64>,
    /// The log, for a table file opened through a logging [`IoFs`].
    log: Option<Arc<Mutex<Vec<TableRead>>>>,
}

impl IoReader {
    fn note(&self, offset: u64, len: usize, block: bool) {
        self.reads.fetch_add(1, Ordering::SeqCst);
        if let Some(l) = &self.log {
            l.lock().unwrap().push(TableRead {
                offset,
                len: len as u64,
                block,
            });
        }
    }
}

impl ReadableFile for IoReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.note(offset, buf.len(), false);
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.note(offset, len, true);
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for IoFs {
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
        let table = path.extension().is_some_and(|e| e == "gtb");
        Ok(Arc::new(IoReader {
            inner: self.inner.open(path)?,
            reads: Arc::clone(&self.reads),
            log: self.log.clone().filter(|_| table),
        }))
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
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
}

/// The text of a caught panic.
pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}
