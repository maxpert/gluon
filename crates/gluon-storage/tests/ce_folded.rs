//! Dictionaries at the edges: the held-out cap, and I/O errors while
//! loading.
//!
//! - **The held-out cap:** `compress::score_dictionary` applies the 256 KiB held-out cap itself:
//!   given 1 MiB of 1 KiB candidates, it scores at most `HELD_OUT_BYTES` of them (whole values, so
//!   at least `HELD_OUT_BYTES` less one value).
//! - **An I/O error loading a dictionary is not remembered:** a packed get whose dictionary read
//!   fails returns `Err(Io)`; the next get, the fault gone, reads the dictionary and answers.
//!
//! Elsewhere: a damaged dictionary is remembered (`cc_dict_charge.rs`), and no context
//! across a read for scans and compactions (`dict_in_place.rs`).
//!
//! Run: `cargo test -p gluon-storage --release --test ce_folded`.

mod audit_util;
mod cc_util;
mod verify_util;

use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use gluon_storage::compress::{self, HELD_OUT_BYTES, ValueEncoder};
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::{Db, Error};

use cc_util::*;

// ───────────────────────────── the held-out cap ─────────────────────────────

#[test]
fn score_dictionary_applies_the_held_out_cap() {
    let mut r = SimRng::new(0xCE_CA00);
    let train: Vec<Vec<u8>> = (0..400).map(|_| text(&mut r, 1_024)).collect();
    let samples: Vec<&[u8]> = train.iter().map(Vec::as_slice).collect();
    let dict = compress::train(&samples, 512)
        .expect("train")
        .expect("fixture: 400 KiB of samples trains");
    let held: Vec<Vec<u8>> = (0..1_024).map(|_| text(&mut r, 1_024)).collect();
    let refs: Vec<&[u8]> = held.iter().map(Vec::as_slice).collect();
    let mut enc = ValueEncoder::new().expect("encoder");
    let s = compress::score_dictionary(&mut enc, &dict, &refs, 512);
    assert!(
        s.held_out_raw <= HELD_OUT_BYTES as u64 && s.held_out_raw + 1_024 > HELD_OUT_BYTES as u64,
        "given 1 MiB of 1 KiB candidates, score_dictionary scored {} raw B: want at most \
         {HELD_OUT_BYTES} (the cap) and no fewer than one value under it: {s:?}",
        s.held_out_raw
    );
}

// ───────────────────────────── an I/O error loading a dictionary ─────────────────────────────

/// Forwards to a `SimFs`; while armed, fails every read of a table file
/// that touches `[lo, hi)`.
#[derive(Debug, Clone)]
struct FailRange {
    inner: SimFs,
    armed: Arc<AtomicBool>,
    lo: Arc<AtomicU64>,
    hi: Arc<AtomicU64>,
    failed: Arc<AtomicU64>,
}

#[derive(Debug)]
struct FailReader {
    inner: Arc<dyn ReadableFile>,
    table: bool,
    fs: FailRange,
}

impl FailReader {
    fn check(&self, offset: u64, len: usize) -> io::Result<()> {
        let f = &self.fs;
        if self.table
            && f.armed.load(Ordering::SeqCst)
            && offset < f.hi.load(Ordering::SeqCst)
            && offset + len as u64 > f.lo.load(Ordering::SeqCst)
        {
            f.failed.fetch_add(1, Ordering::SeqCst);
            return Err(io::Error::other("injected: dictionary read"));
        }
        Ok(())
    }
}

impl ReadableFile for FailReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.check(offset, buf.len())?;
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.check(offset, len)?;
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for FailRange {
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
        Ok(Arc::new(FailReader {
            inner: self.inner.open(path)?,
            table: path.extension().is_some_and(|e| e == "gtb"),
            fs: self.clone(),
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

/// The table cache keeps a `Corruption` as `Bad` and must not keep an `Io`: the next read tries the
/// region again.
#[test]
fn an_io_error_loading_a_dictionary_is_not_remembered() {
    let fx = packed_store();
    let at = fx.dict_range();
    let fs = FailRange {
        inner: fx.fs.clone(),
        armed: Arc::new(AtomicBool::new(false)),
        lo: Arc::new(AtomicU64::new(at.start)),
        hi: Arc::new(AtomicU64::new(at.end)),
        failed: Arc::new(AtomicU64::new(0)),
    };
    let db = Db::open(Arc::new(fs.clone()), verify_util::dir(), fx.opts.clone()).expect("open");
    db.check_table_cache().expect("load the tables");
    let k = &fx.packed[0];
    fs.armed.store(true, Ordering::SeqCst);
    let got = no_panic(|| db.get(k)).unwrap_or_else(|p| panic!("get panicked: {p}"));
    assert!(
        fs.failed.load(Ordering::SeqCst) > 0,
        "fixture: the first packed get read the dictionary region"
    );
    assert!(
        matches!(got, Err(Error::Io(_))),
        "the get whose dictionary read failed: want Err(Io), got {:?}",
        got.map(|v| v.map(|v| v.len()))
    );
    fs.armed.store(false, Ordering::SeqCst);
    fx.check(&db, k, "after the fault");
    for k in fx.packed.iter().take(30) {
        fx.check(&db, k, "after the fault");
    }
    db.close().unwrap();
}
