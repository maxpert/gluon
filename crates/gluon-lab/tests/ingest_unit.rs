//! Spike P2: the rules behind acceptance 1, one at a time, and flush
//! (`the design notes`, Build 1 to 4).
//!
//! - Reads during ingest: the active buffer first, then frozen runs newest
//!   to oldest; a tombstone hides older values; an empty value is a value.
//! - Capacity: a full buffer refuses a record and is left unchanged;
//!   `Ingest` seals instead, and no run holds more than the capacity.
//! - Limits: 1,024-byte keys and 2,048-byte values are accepted, one byte
//!   more is refused and changes nothing.
//! - Pages: page breaks that design 03 §1.3 fixes (256 entries per page,
//!   an entry that does not fit in 4,072 bytes starts a new page).
//! - Flush: the file holds exactly the run's bytes, written with one append
//!   and one sync through `Fs`; `Fs` errors are returned, not panics.

use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gluon_lab::ingest::{
    ActiveBuffer, Ingest, IngestError, Lookup, MAX_KEY_LEN, MAX_VALUE_LEN, PAGE_SIZE, SealSort,
    flush,
};
use gluon_simd::SimdLevel;
use gluon_storage::fs::{Fs, ReadableFile, SimFs, WritableFile};
use gluon_storage::key::Kind;

fn sorts() -> Vec<SealSort> {
    std::iter::once(SealSort::Scalar)
        .chain(SimdLevel::available().into_iter().map(SealSort::Simd))
        .collect()
}

const CAP: usize = 64 << 10;

// ---------------------------------------------------------------------------
// Reads during ingest

#[test]
fn empty_ingest_reads_nothing_and_seal_is_a_no_op() {
    for sort in sorts() {
        let mut ing = Ingest::new(CAP, sort);
        assert_eq!(ing.get(b""), None, "{sort:?}");
        assert_eq!(ing.get(b"k"), None, "{sort:?}");
        assert_eq!(ing.iter().count(), 0, "{sort:?}");
        assert!(ing.seal().is_none(), "{sort:?}: sealing an empty buffer");
        assert!(ing.frozen().is_empty(), "{sort:?}");
        assert!(ing.active().is_empty(), "{sort:?}");
    }
}

#[test]
fn active_buffer_returns_the_newest_version() {
    let mut buf = ActiveBuffer::with_capacity(CAP);
    assert!(buf.is_empty());
    assert_eq!(buf.get(b"k"), None);
    buf.put(1, b"k", b"v1").unwrap();
    assert_eq!(buf.get(b"k"), Some(Lookup::Value(b"v1")));
    buf.put(2, b"k", b"v2").unwrap();
    assert_eq!(buf.get(b"k"), Some(Lookup::Value(b"v2")));
    buf.delete(3, b"k").unwrap();
    assert_eq!(buf.get(b"k"), Some(Lookup::Deleted));
    buf.put(4, b"k", b"").unwrap();
    assert_eq!(buf.get(b"k"), Some(Lookup::Value(b"")));
    assert_eq!(buf.get(b"other"), None);
    assert_eq!(buf.len(), 4, "every version is a record");
}

#[test]
fn ingest_reads_active_first_then_runs_newest_to_oldest() {
    for sort in sorts() {
        let mut ing = Ingest::new(CAP, sort);
        ing.put(b"k", b"a").unwrap();
        ing.put(b"only-old", b"x").unwrap();
        assert!(ing.seal().is_some());
        ing.put(b"k", b"b").unwrap();
        assert!(ing.seal().is_some());
        assert_eq!(ing.frozen().len(), 2);
        assert_eq!(ing.get(b"k"), Some(&b"b"[..]), "{sort:?}: newest run wins");
        assert_eq!(
            ing.get(b"only-old"),
            Some(&b"x"[..]),
            "{sort:?}: oldest run is read"
        );

        ing.delete(b"k").unwrap();
        assert_eq!(ing.get(b"k"), None, "{sort:?}: active tombstone hides runs");
        assert!(ing.seal().is_some());
        assert_eq!(
            ing.get(b"k"),
            None,
            "{sort:?}: run tombstone hides older runs"
        );

        ing.put(b"k", b"c").unwrap();
        assert_eq!(
            ing.get(b"k"),
            Some(&b"c"[..]),
            "{sort:?}: active value over runs"
        );
        ing.put(b"k", b"").unwrap();
        assert_eq!(
            ing.get(b"k"),
            Some(&b""[..]),
            "{sort:?}: empty value is a value"
        );

        let all: Vec<(Vec<u8>, Vec<u8>)> = ing.iter().collect();
        assert_eq!(
            all,
            vec![
                (b"k".to_vec(), b"".to_vec()),
                (b"only-old".to_vec(), b"x".to_vec())
            ],
            "{sort:?}"
        );
    }
}

#[test]
fn frozen_run_get_and_iter_see_every_kind() {
    for sort in sorts() {
        let mut buf = ActiveBuffer::with_capacity(CAP);
        buf.put(1, b"b", b"old").unwrap();
        buf.put(2, b"a", b"va").unwrap();
        buf.delete(3, b"c").unwrap();
        buf.put(4, b"b", b"new").unwrap();
        let run = buf.seal(9, sort);
        assert_eq!(run.object_id(), 9);
        assert_eq!(run.get(b"a"), Some(Lookup::Value(b"va")), "{sort:?}");
        assert_eq!(run.get(b"b"), Some(Lookup::Value(b"new")), "{sort:?}");
        assert_eq!(run.get(b"c"), Some(Lookup::Deleted), "{sort:?}");
        assert_eq!(run.get(b"d"), None, "{sort:?}");
        assert_eq!(run.get(b""), None, "{sort:?}");

        let entries: Vec<_> = run.iter().collect();
        assert_eq!(entries[0].key, b"a");
        assert_eq!(entries[1].key, b"b");
        assert_eq!((entries[1].seq, &entries[1].value[..]), (4, &b"new"[..]));
        let last = entries.last().unwrap();
        assert_eq!(
            (&last.key[..], last.kind, &last.value[..]),
            (&b"c"[..], Kind::Tombstone, &b""[..]),
            "{sort:?}: tombstones are kept in the run"
        );
        // Older versions, if kept, follow the newest in seq-descending order.
        let b_seqs: Vec<u64> = entries
            .iter()
            .filter(|e| e.key == b"b")
            .map(|e| e.seq)
            .collect();
        assert_eq!(b_seqs[0], 4, "{sort:?}");
        assert!(
            b_seqs.windows(2).all(|w| w[0] > w[1]),
            "{sort:?}: {b_seqs:?}"
        );
        // Sealing leaves the buffer readable and unchanged.
        assert_eq!(buf.get(b"b"), Some(Lookup::Value(b"new")));
        assert_eq!(buf.len(), 4);
    }
}

#[test]
fn seal_keeps_every_read_the_same() {
    for sort in sorts() {
        let mut ing = Ingest::new(CAP, sort);
        let keys: Vec<Vec<u8>> = (0u32..200)
            .map(|i| (i * 7919 % 200).to_be_bytes().to_vec())
            .collect();
        for (i, k) in keys.iter().enumerate() {
            if i % 3 == 2 {
                ing.delete(k).unwrap();
            } else {
                ing.put(k, &[i as u8; 10]).unwrap();
            }
        }
        let before: Vec<Option<Vec<u8>>> = keys
            .iter()
            .map(|k| ing.get(k).map(<[u8]>::to_vec))
            .collect();
        let iter_before: Vec<_> = ing.iter().collect();
        assert!(ing.seal().is_some());
        let after: Vec<Option<Vec<u8>>> = keys
            .iter()
            .map(|k| ing.get(k).map(<[u8]>::to_vec))
            .collect();
        assert_eq!(before, after, "{sort:?}");
        assert_eq!(iter_before, ing.iter().collect::<Vec<_>>(), "{sort:?}");
    }
}

#[test]
fn seqs_rise_by_one_from_one() {
    let mut ing = Ingest::new(CAP, SealSort::Scalar);
    assert_eq!(ing.put(b"a", b"1"), Ok(1));
    assert_eq!(ing.delete(b"a"), Ok(2));
    ing.seal();
    assert_eq!(ing.put(b"b", b"2"), Ok(3));
}

// ---------------------------------------------------------------------------
// Limits

#[test]
fn largest_key_and_value_are_accepted_and_one_more_is_refused() {
    for sort in sorts() {
        let mut ing = Ingest::new(CAP, sort);
        let k = vec![0xFF; MAX_KEY_LEN];
        let v = vec![0xAB; MAX_VALUE_LEN];
        ing.put(&k, &v).unwrap();
        ing.put(&[], &[]).unwrap();

        let long_key = vec![0xFF; MAX_KEY_LEN + 1];
        assert_eq!(
            ing.put(&long_key, b"x"),
            Err(IngestError::KeyTooLong(MAX_KEY_LEN + 1))
        );
        assert_eq!(
            ing.delete(&long_key),
            Err(IngestError::KeyTooLong(MAX_KEY_LEN + 1))
        );
        assert_eq!(
            ing.put(b"k", &vec![0; MAX_VALUE_LEN + 1]),
            Err(IngestError::ValueTooLong(MAX_VALUE_LEN + 1))
        );
        // Refused writes take no seq and change nothing.
        assert_eq!(ing.active().len(), 2, "{sort:?}");
        assert_eq!(ing.get(b"k"), None);
        assert_eq!(
            ing.put(b"z", b"z"),
            Ok(3),
            "{sort:?}: refused writes took a seq"
        );

        assert!(ing.seal().is_some());
        assert_eq!(ing.get(&k), Some(&v[..]), "{sort:?}");
        assert_eq!(ing.get(&[]), Some(&[][..]), "{sort:?}");
        assert_eq!(ing.get(&k[..MAX_KEY_LEN - 1]), None, "{sort:?}");
    }
}

// ---------------------------------------------------------------------------
// Capacity

#[test]
fn full_buffer_refuses_a_record_and_is_unchanged() {
    let cap = 8 << 10;
    let mut buf = ActiveBuffer::with_capacity(cap);
    assert_eq!(buf.capacity(), cap);
    let mut seq = 0u64;
    let mut payload = 0usize;
    loop {
        seq += 1;
        let key = seq.to_be_bytes();
        match buf.put(seq, &key, &[7u8; 100]) {
            Ok(()) => payload += key.len() + 100,
            Err(e) => {
                assert_eq!(e, IngestError::Full);
                break;
            }
        }
        assert!(buf.used() <= cap, "used {} of {cap}", buf.used());
        assert!(
            buf.used() >= payload,
            "used {} below payload {payload}",
            buf.used()
        );
        assert!(seq < 10_000, "a buffer of {cap} bytes never filled");
    }
    let (len, used) = (buf.len(), buf.used());
    assert!(len > 1);
    assert_eq!(len as u64, seq - 1);
    // Refusals change nothing, deletes included.
    assert_eq!(
        buf.put(seq, b"another", &[7u8; 100]),
        Err(IngestError::Full)
    );
    assert_eq!(buf.get(&seq.to_be_bytes()), None);
    assert_eq!(buf.get(b"another"), None);
    assert_eq!((buf.len(), buf.used()), (len, used));
    for s in 1..seq {
        assert_eq!(
            buf.get(&s.to_be_bytes()),
            Some(Lookup::Value(&[7u8; 100][..]))
        );
    }
    let run = buf.seal(1, SealSort::Scalar);
    assert_eq!(run.len(), len);
}

#[test]
fn ingest_seals_when_full_and_no_run_exceeds_the_capacity() {
    let cap = 8 << 10;
    for sort in sorts() {
        let mut ing = Ingest::new(cap, sort);
        let n = 500u64;
        for i in 0..n {
            ing.put(&(i * 2654435761 % 1000).to_be_bytes(), &[i as u8; 100])
                .unwrap();
            assert!(
                ing.active().used() <= cap,
                "{sort:?}: used {}",
                ing.active().used()
            );
        }
        let total = n as usize * (8 + 100);
        // Each buffer held at most `cap` bytes of keys and values.
        assert!(
            ing.frozen().len() + 1 >= total.div_ceil(cap),
            "{sort:?}: {} runs for {total} bytes at capacity {cap}",
            ing.frozen().len()
        );
        for run in ing.frozen() {
            let payload: usize = run.iter().map(|e| e.key.len() + e.value.len()).sum();
            assert!(
                payload <= cap,
                "{sort:?}: run {} holds {payload}",
                run.object_id()
            );
        }
        let ids: Vec<u64> = ing.frozen().iter().map(|r| r.object_id()).collect();
        assert!(
            ids.windows(2).all(|w| w[0] > w[1]),
            "{sort:?}: not newest first: {ids:?}"
        );
        for i in 0..n {
            let k = (i * 2654435761 % 1000).to_be_bytes();
            assert!(ing.get(&k).is_some(), "{sort:?}: lost key {i}");
        }
    }
}

#[test]
fn largest_record_fits_the_smallest_supported_capacity() {
    // Ingest::new's contract: any capacity of at least 8 KiB takes every
    // record within the limits.
    for sort in sorts() {
        let mut ing = Ingest::new(8 << 10, sort);
        for i in 0..6u8 {
            let mut k = vec![0xFF; MAX_KEY_LEN];
            k[0] = i;
            ing.put(&k, &vec![i; MAX_VALUE_LEN]).unwrap();
        }
        assert!(
            ing.frozen().len() >= 2,
            "{sort:?}: {} runs",
            ing.frozen().len()
        );
        for i in 0..6u8 {
            let mut k = vec![0xFF; MAX_KEY_LEN];
            k[0] = i;
            assert_eq!(ing.get(&k), Some(&vec![i; MAX_VALUE_LEN][..]), "{sort:?}");
        }
    }
}

// ---------------------------------------------------------------------------
// Page breaks (design 03 §1.3 builder rules)

fn page_ns(bytes: &[u8]) -> Vec<u16> {
    assert_eq!(bytes.len() % PAGE_SIZE, 0);
    bytes
        .as_chunks::<PAGE_SIZE>()
        .0
        .iter()
        .map(|p| u16::from_le_bytes([p[4], p[5]]))
        .collect()
}

#[test]
fn a_page_holds_at_most_256_entries() {
    for sort in sorts() {
        let mut buf = ActiveBuffer::with_capacity(CAP);
        for i in 0..257u16 {
            // Reverse order, so the sort has work to do.
            buf.put(u64::from(i) + 1, &(256 - i).to_be_bytes(), b"")
                .unwrap();
        }
        let run = buf.seal(1, sort);
        assert_eq!(page_ns(run.bytes()), vec![256, 1], "{sort:?}");
        assert_eq!(run.page_count(), 2);
        assert_eq!(run.len(), 257);
    }
}

#[test]
fn an_entry_that_does_not_fit_starts_a_new_page() {
    // Two inline values of 2,048 bytes need 4,096 bytes: more than a page's
    // 4,072-byte payload. Each entry gets its own page.
    for sort in sorts() {
        let mut buf = ActiveBuffer::with_capacity(CAP);
        for i in 0..3u8 {
            buf.put(u64::from(i) + 1, &[2 - i], &[i; MAX_VALUE_LEN])
                .unwrap();
        }
        let run = buf.seal(1, sort);
        assert_eq!(page_ns(run.bytes()), vec![1, 1, 1], "{sort:?}");
        // The largest entry (1,024-byte key, 2,048-byte value) fits one page.
        let mut buf = ActiveBuffer::with_capacity(CAP);
        buf.put(1, &[0xFF; MAX_KEY_LEN], &[1; MAX_VALUE_LEN])
            .unwrap();
        let run = buf.seal(2, sort);
        assert_eq!(page_ns(run.bytes()), vec![1], "{sort:?}");
    }
}

// ---------------------------------------------------------------------------
// Flush

#[derive(Debug, Default)]
struct Counts {
    creates: AtomicU64,
    appends: AtomicU64,
    syncs: AtomicU64,
}

/// `SimFs` that counts creates, appends and file syncs.
#[derive(Debug, Clone)]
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
        self.counts.appends.fetch_add(1, Ordering::Relaxed);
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

fn sample_run(object_id: u64) -> gluon_lab::ingest::FrozenRun {
    let mut buf = ActiveBuffer::with_capacity(1 << 20);
    for i in 0..2000u64 {
        let k = format!(
            "tenant-{:04}:entity-customer-orders:id-{:010}",
            i % 3,
            i * 7 % 2000
        );
        if i % 9 == 0 {
            buf.delete(i + 1, k.as_bytes()).unwrap();
        } else {
            buf.put(i + 1, k.as_bytes(), &[i as u8; 100]).unwrap();
        }
    }
    buf.seal(object_id, SealSort::Scalar)
}

#[test]
fn flush_writes_the_run_bytes_with_one_append_and_one_sync() {
    let run = sample_run(5);
    assert!(run.page_count() > 1, "sample run should span pages");
    let fs = CountingFs {
        inner: SimFs::new(),
        counts: Arc::default(),
    };
    fs.create_dir_all(Path::new("/runs")).unwrap();
    let path = Path::new("/runs/0000000000000005.run");
    flush(&run, &fs, path).unwrap();
    assert_eq!(fs.counts.creates.load(Ordering::Relaxed), 1, "creates");
    assert_eq!(fs.counts.appends.load(Ordering::Relaxed), 1, "appends");
    assert_eq!(fs.counts.syncs.load(Ordering::Relaxed), 1, "syncs");
    let file = fs.read_all(path).unwrap();
    assert_eq!(file.len(), run.page_count() * PAGE_SIZE);
    assert!(
        file == run.bytes(),
        "flushed bytes differ from the run's pages"
    );
}

#[test]
fn flush_returns_fs_errors() {
    let run = sample_run(6);
    let fs = SimFs::new();
    fs.create_dir_all(Path::new("/runs")).unwrap();

    // The path already exists: `Fs::create` refuses it.
    let taken = Path::new("/runs/taken.run");
    fs.create(taken).unwrap();
    assert!(
        flush(&run, &fs, taken).is_err(),
        "flush over an existing file"
    );

    // The sync fails.
    fs.set_fail_syncs(true);
    assert!(
        flush(&run, &fs, Path::new("/runs/nosync.run")).is_err(),
        "flush whose sync fails"
    );
    fs.set_fail_syncs(false);

    // Power is cut.
    fs.cut_power();
    assert!(
        flush(&run, &fs, Path::new("/runs/off.run")).is_err(),
        "flush with the power off"
    );
}

#[test]
fn flushed_bytes_do_not_depend_on_the_sort() {
    let mut buf = ActiveBuffer::with_capacity(1 << 20);
    for i in 0..1000u64 {
        buf.put(i + 1, &(i * 7919 % 1000).to_le_bytes(), &[3; 50])
            .unwrap();
    }
    let fs = SimFs::new();
    fs.create_dir_all(Path::new("/r")).unwrap();
    let mut files = Vec::new();
    for (i, sort) in sorts().into_iter().enumerate() {
        let p = format!("/r/{i}.run");
        flush(&buf.seal(1, sort), &fs, Path::new(&p)).unwrap();
        files.push((sort, fs.read_all(Path::new(&p)).unwrap()));
    }
    for (sort, f) in &files[1..] {
        assert!(
            *f == files[0].1,
            "{sort:?}: flushed file differs from Scalar's"
        );
    }
}
