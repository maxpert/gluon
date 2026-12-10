//! Slice 005 (engine), criterion 4: a `StdFs` round trip in a temporary
//! directory under the target dir (`CARGO_TARGET_TMPDIR`).
//!
//! `StdFs` buffers appends in user space until `sync`, so these tests call
//! `sync_wal` (or write with `sync = true`) before dropping the store: the
//! spec does not say whether dropping a `Db` syncs anything.

// Dropping a `Db` or a `Snapshot` closes or releases it; the red stub's
// types have no drop glue yet, which this lint would flag.
#![allow(clippy::drop_non_drop)]

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use gluon_storage::fs::{Fs, StdFs};
use gluon_storage::{Db, Options, WriteBatch};

const KEYS: u32 = 50_000;

/// A fresh directory for one test; removed again when the test passes.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("gluon-fs_std-{name}-{}", std::process::id()));
        if p.exists() {
            std::fs::remove_dir_all(&p).unwrap();
        }
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

fn opts() -> Options {
    Options {
        memtable_bytes: 256 << 10,
        wal_segment_bytes: 256 << 10,
        block_bytes: 4096,
        table_bytes: 512 << 10,
        l0_compaction_trigger: 4,
        level_base_bytes: 2 << 20,
        level_multiplier: 4,
        sync_writes: false,
    }
}

fn open(dir: &TempDir) -> Db {
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    Db::open(fs, &dir.0, opts()).unwrap_or_else(|e| panic!("open {}: {e}", dir.0.display()))
}

fn key(i: u32) -> Vec<u8> {
    format!("key{i:08}").into_bytes()
}

fn value(i: u32) -> Vec<u8> {
    let mut v = format!("value-{i:08}-").into_bytes();
    v.resize(14 + (i % 50) as usize, b'.');
    v
}

/// Every check the criterion asks for: each key by `get` and by
/// `multi_get`, a full scan, and a bounded scan with a limit.
fn check_all(db: &Db, m: &BTreeMap<Vec<u8>, Vec<u8>>, ctx: &str) {
    for i in (0..KEYS).step_by(7) {
        let k = key(i);
        assert_eq!(db.get(&k).unwrap().as_ref(), m.get(&k), "{ctx}: get {i}");
    }
    let keys: Vec<Vec<u8>> = (0..KEYS).map(key).collect();
    for chunk in keys.chunks(1000) {
        let refs: Vec<&[u8]> = chunk.iter().map(Vec::as_slice).collect();
        let got = db.multi_get(&refs).unwrap();
        for (k, g) in chunk.iter().zip(got) {
            assert_eq!(
                g.as_ref(),
                m.get(k),
                "{ctx}: multi_get {}",
                k.escape_ascii()
            );
        }
    }
    let all = db.scan(b"", None, usize::MAX).unwrap();
    assert_eq!(all.len(), m.len(), "{ctx}: full scan count");
    assert!(
        all.iter().zip(m).all(|(a, (k, v))| a.0 == *k && a.1 == *v),
        "{ctx}: full scan differs from the model"
    );
    let (lo, hi) = (key(12_345), key(23_456));
    let got = db.scan(&lo, Some(&hi), 500).unwrap();
    let want: Vec<(Vec<u8>, Vec<u8>)> = m
        .range(lo.clone()..hi.clone())
        .take(500)
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    assert!(got == want, "{ctx}: bounded scan");
}

/// Write 50k keys in a scattered order, reopen, read them all and scan.
/// Then delete some, flush, compact, reopen and check again.
#[test]
fn std_fs_round_trip_50k_keys() {
    let dir = TempDir::new("round-trip");
    let mut m = BTreeMap::new();
    let db = open(&dir);
    let mut b = WriteBatch::new();
    for n in 0..KEYS {
        // 7919 is coprime with 50 000, so this visits every key once.
        let i = (n * 7919) % KEYS;
        b.put(&key(i), &value(i));
        m.insert(key(i), value(i));
        if b.len() == 100 {
            db.write(&b, false).unwrap();
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, false).unwrap();
    }
    db.sync_wal().unwrap();
    check_all(&db, &m, "before reopen");
    drop(db);

    let db = open(&dir);
    check_all(&db, &m, "reopened");

    for i in (0..KEYS).step_by(10) {
        db.delete(&key(i)).unwrap();
        m.remove(&key(i));
    }
    db.flush().unwrap();
    db.compact().unwrap();
    db.put(b"key99999999", b"last, synced").unwrap();
    m.insert(b"key99999999".to_vec(), b"last, synced".to_vec());
    db.sync_wal().unwrap();
    drop(db);

    let db = open(&dir);
    check_all(&db, &m, "after deletes, compaction and a second reopen");
}

/// An empty store reopens empty, and a synced write survives a reopen.
#[test]
fn std_fs_empty_store_and_synced_write() {
    let dir = TempDir::new("empty");
    drop(open(&dir));
    let db = open(&dir);
    assert!(db.scan(b"", None, usize::MAX).unwrap().is_empty());
    let mut b = WriteBatch::new();
    b.put(b"k", b"v");
    db.write(&b, true).unwrap();
    drop(db);
    let db = open(&dir);
    assert_eq!(db.get(b"k").unwrap(), Some(b"v".to_vec()));
}
