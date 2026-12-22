//! Shared by the targets that open a whole store on `SimFs`: a reader of the input, the
//! primitives of FORMAT.md §1 written again (not the engine's), the files of a store, and an
//! allocator that measures the peak.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use gluon_storage::compress::CompressionOptions;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, Error, Options};
use xxhash_rust::xxh3::xxh3_64_with_seed;

pub const DIR: &str = "/db";
pub const MAX_SEQ: u64 = (1 << 56) - 1;
pub const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");
pub const SEED_WAL: u64 = u64::from_le_bytes(*b"GLN-WAL-");
pub const SEED_WAL_HEAD: u64 = u64::from_le_bytes(*b"GLN-WALH");

pub type Pairs = Vec<(Vec<u8>, Vec<u8>)>;
pub type Files = BTreeMap<String, Vec<u8>>;

/// `H` of FORMAT.md §1.
pub fn h(b: &[u8], seed: u64) -> u64 {
    xxh3_64_with_seed(b, seed)
}

// ---------------------------------------------------------------------------
// The allocator.

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

/// Forwards to `System` (AddressSanitizer's, in these builds) and tracks the live bytes.
pub struct Meter;

fn grew(n: usize) {
    let live = LIVE.fetch_add(n, Relaxed) + n;
    PEAK.fetch_max(live, Relaxed);
}

// SAFETY: every method forwards to `System` with the caller's arguments unchanged, so `System`'s
// guarantees carry over. The counters are static atomics, which never allocate.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        grew(l.size());
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(l) }
    }

    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        grew(l.size());
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(l) }
    }

    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        // Both blocks may exist at once.
        grew(n);
        LIVE.fetch_sub(l.size(), Relaxed);
        // SAFETY: forwarded unchanged; `p` came from `System`.
        unsafe { System.realloc(p, l, n) }
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Relaxed);
        // SAFETY: forwarded unchanged; `p` came from `System`.
        unsafe { System.dealloc(p, l) }
    }
}

/// What `f` returns, and the most bytes it held at once.
pub fn peak<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = LIVE.load(Relaxed);
    PEAK.store(before, Relaxed);
    let r = f();
    (r, PEAK.load(Relaxed).saturating_sub(before))
}

// ---------------------------------------------------------------------------
// The input.

/// The rest of the input. Past its end every read gives zeros or nothing.
pub struct Input<'a>(pub &'a [u8]);

impl<'a> Input<'a> {
    pub fn done(&self) -> bool {
        self.0.is_empty()
    }

    pub fn u8(&mut self) -> u8 {
        self.take(1).first().copied().unwrap_or(0)
    }

    /// Up to `n` bytes.
    pub fn take(&mut self, n: usize) -> &'a [u8] {
        let (a, b) = self.0.split_at(n.min(self.0.len()));
        self.0 = b;
        a
    }

    pub fn u64(&mut self) -> u64 {
        let mut b = [0; 8];
        let t = self.take(8);
        b[..t.len()].copy_from_slice(t);
        u64::from_le_bytes(b)
    }
}

// ---------------------------------------------------------------------------
// Bytes, by FORMAT.md §1.

pub fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v > 0x7F {
        out.push(v as u8 | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

pub fn u32_at(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes(
        b.get(at..at.checked_add(4)?)?.try_into().ok()?,
    ))
}

pub fn u64_at(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_le_bytes(
        b.get(at..at.checked_add(8)?)?.try_into().ok()?,
    ))
}

/// A cursor over the fields of a payload: `None` once a field does not fit.
#[derive(Clone)]
pub struct Fields<'a>(pub &'a [u8]);

impl<'a> Fields<'a> {
    pub fn take(&mut self, n: u64) -> Option<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(usize::try_from(n).ok()?)?;
        self.0 = b;
        Some(a)
    }

    pub fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }

    pub fn u32(&mut self) -> Option<u32> {
        u32_at(self.take(4)?, 0)
    }

    pub fn u64(&mut self) -> Option<u64> {
        u64_at(self.take(8)?, 0)
    }

    /// Canonical LEB128.
    pub fn varint(&mut self) -> Option<u64> {
        let len = self.0.iter().take(10).position(|b| b & 0x80 == 0)? + 1;
        let b = self.take(len as u64)?;
        if (len > 1 && b[len - 1] == 0) || (len == 10 && b[9] > 1) {
            return None;
        }
        Some((b.iter().rev()).fold(0, |v, x| v << 7 | u64::from(x & 0x7F)))
    }

    pub fn bytes(&mut self) -> Option<&'a [u8]> {
        let n = self.varint()?;
        self.take(n)
    }
}

// ---------------------------------------------------------------------------
// The store.

/// An empty store directory: no `CURRENT`, no manifest.
pub fn empty_dir() -> SimFs {
    let fs = SimFs::new();
    fs.create_dir_all(&Path::new(DIR).join("wal")).unwrap();
    fs
}

/// Writes `bytes` to `name` in the store.
pub fn put_file(fs: &SimFs, name: &str, bytes: &[u8]) {
    let mut f = fs.create(&Path::new(DIR).join(name)).unwrap();
    f.append(bytes).unwrap();
    f.sync().unwrap();
}

/// Every file of the store, by its path in it.
pub fn files(fs: &SimFs) -> Files {
    let mut out = Files::new();
    for d in ["", "wal/", "lost/"] {
        for n in fs.list(&Path::new(DIR).join(d)).unwrap_or_default() {
            if n != "wal" && n != "lost" {
                let name = format!("{d}{n}");
                let bytes = fs.read_all(&Path::new(DIR).join(&name)).unwrap();
                out.insert(name, bytes);
            }
        }
    }
    out
}

/// Panics with the names of the files that differ.
pub fn assert_unchanged(fs: &SimFs, before: &Files, what: &str) {
    let now = files(fs);
    let names = before.keys().chain(now.keys());
    let changed: Vec<_> = names.filter(|&n| before.get(n) != now.get(n)).collect();
    assert!(changed.is_empty(), "{what} changed {changed:?}");
}

/// The smallest budgets, no caches, no reserve file, no background threads.
pub fn options() -> Options {
    let mut o = Options::legacy_runs();
    o.background = Background::Inline;
    o.memtable_bytes = 64 << 10;
    // Low, so that a few hundred range deletes make a replay flush.
    o.memtable_range_del_bytes = 4 << 10;
    o.wal_segment_bytes = 64 << 10;
    o.block_cache_bytes = 0;
    o.wire_frames = false;
    o.adaptive_io = false;
    o.reserve_bytes = Some(0);
    o.max_open_files = Some(64);
    o.compression = CompressionOptions::off();
    o.compression.decoder_contexts = 1;
    o
}

pub fn open(fs: &SimFs, o: &Options) -> gluon_storage::Result<Db> {
    let fs: Arc<dyn Fs> = Arc::new(fs.clone());
    Db::open(fs, Path::new(DIR), o.clone())
}

pub fn contents(db: &Db) -> Pairs {
    db.scan(b"", None, usize::MAX).unwrap()
}

/// How an open may refuse a store.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    Corrupt,
    Newer,
    /// A version 1 log header.
    Old,
}

/// Any other error is a finding.
pub fn refusal(e: &Error) -> Refusal {
    match e {
        Error::Corruption(_) => Refusal::Corrupt,
        Error::UnsupportedVersion { .. } => Refusal::Newer,
        Error::InvalidArgument(m) if m.contains("is WAL version 1") => Refusal::Old,
        e => panic!("not a refusal of the store's bytes: {e:?}"),
    }
}
