//! Slice 059 review 1, M1 (`the design notes` §8):
//! the WAL is verified record by record, not segment by segment.
//!
//! - Only `[0, limit)` of each segment is read, streamed through the
//!   1 MiB scratch ([`SCRATCH_BYTES`]); a record larger than the scratch
//!   is read alone and charged at its size.
//! - A non-tail segment's `limit` is its successor's `prev_end`.
//! - A tail with nothing synced reads only its header.
//!
//! So a verify never holds more than the scratch plus the largest record,
//! however large the segments or their unsynced tails. The peak charge is
//! sampled around every read the verify makes (`verify_mem_util`'s module
//! docs).
//!
//! The stores are cheap: unsynced writes of large values, no flush, no
//! table. The bound allows [`SLACK`] above the scratch and the largest
//! record (record headers and links, a header read); it is far below a
//! single segment.

mod verify_mem_util;

use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::verify::SCRATCH_BYTES;
use gluon_storage::{Db, Options, WriteBatch};

use verify_mem_util::{MIB, WatchFs, is_wal};

const DIR: &str = "/db";
/// Allowed above the scratch plus the largest record.
const SLACK: u64 = 64 << 10;

fn dir() -> &'static Path {
    Path::new(DIR)
}

/// Large memtables (nothing is flushed), no reserve file, Inline.
fn opts(wal_segment_bytes: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 160 << 20;
    o.max_imms = 1;
    o.memory_budget = 1 << 30;
    o.wal_segment_bytes = wal_segment_bytes;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o
}

fn value(seed: u64, len: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(len + 8);
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    while v.len() < len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v.extend_from_slice(&x.to_le_bytes());
    }
    v.truncate(len);
    v
}

/// Writes one batch of one put, `len`-byte value; returns its encoded
/// length.
fn put(db: &Db, i: u64, len: usize, sync: bool) -> u64 {
    let mut b = WriteBatch::new();
    b.put(format!("k{i:08}").as_bytes(), &value(i, len));
    db.write(&b, sync)
        .unwrap_or_else(|e| panic!("write {i}: {e}"));
    b.encoded_len() as u64
}

/// The live segments' names and lengths, ascending.
fn segments(fs: &SimFs) -> Vec<(String, u64)> {
    let f: Arc<dyn Fs> = Arc::new(fs.clone());
    let wal = dir().join("wal");
    let mut names: Vec<String> = f
        .list(&wal)
        .expect("list wal/")
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    names.sort();
    names
        .into_iter()
        .map(|n| {
            let len = f.open(&wal.join(&n)).expect("open a segment").len();
            (n, len)
        })
        .collect()
}

/// M1 (the ruling's test): a synced chain of several 4 MiB segments
/// (128 KiB records), then, after a reopen with 256 MiB segments, a live
/// segment holding 64 MiB of unsynced records (256 KiB each). The verify
/// checks every synced record and holds at most the scratch plus the
/// largest record: today it holds a whole segment.
#[test]
fn m1_wal_verify_holds_scratch_plus_largest_record() {
    let fs = SimFs::new();
    // The synced chain.
    let mut largest = 0u64;
    let mut synced_records = 0u64;
    {
        let db = Db::open(Arc::new(fs.clone()), dir(), opts(4 * MIB))
            .unwrap_or_else(|e| panic!("open 1: {e}"));
        for i in 0..96 {
            largest = largest.max(put(&db, i, 128 << 10, false));
            synced_records += 1;
        }
        db.sync_wal().expect("sync_wal");
        db.close().expect("close 1");
    }
    let chain = segments(&fs);
    assert!(
        chain.len() >= 3,
        "test bug: the synced chain has several segments, got {chain:?}"
    );
    // The unsynced tail.
    let (wfs, watch) = WatchFs::wrap(Arc::new(fs.clone()));
    let db =
        Arc::new(Db::open(wfs, dir(), opts(256 * MIB)).unwrap_or_else(|e| panic!("open 2: {e}")));
    for i in 0..256 {
        largest = largest.max(put(&db, 1_000 + i, 256 << 10, false));
    }
    let segs = segments(&fs);
    let (tail, tail_len) = segs.last().cloned().expect("a tail");
    assert!(
        tail_len >= 64 * MIB,
        "test bug: the tail {tail} holds {tail_len} B, not 64 MiB of unsynced records"
    );
    let (r, o) = watch.verify(&db);
    let bound = SCRATCH_BYTES + largest + SLACK;
    eprintln!(
        "M1: segments {segs:?}; verify charge base {} peak {} (delta {}) after {}; bound \
         {bound} (largest record {largest} B); {} WAL bytes read",
        o.base,
        o.peak,
        o.delta(),
        o.after,
        o.bytes_read(is_wal)
    );
    assert!(r.is_clean(), "the store verifies clean: {:?}", r.problems);
    assert_eq!(
        r.wal_records, synced_records,
        "verify checks every synced record and no unsynced one"
    );
    assert_eq!(r.wal_segments, segs.len() as u64, "every live segment");
    assert!(
        o.delta() <= bound,
        "verify held {} B of background charge above the {} B before it; at most the scratch \
         ({SCRATCH_BYTES} B) plus the largest record ({largest} B) plus {SLACK} B. Segments: \
         {segs:?}",
        o.delta(),
        o.base
    );
    assert_eq!(o.after, o.base, "verify released its charges");
}

/// M1: a tail with nothing synced reads only its header: of the 64 MiB
/// the live segment holds, the verify reads at most one page (its header,
/// and the header its predecessor's check reads for `prev_end`).
#[test]
fn m1_unsynced_tail_reads_only_its_header() {
    let fs = SimFs::new();
    {
        let db = Db::open(Arc::new(fs.clone()), dir(), opts(4 * MIB))
            .unwrap_or_else(|e| panic!("open 1: {e}"));
        for i in 0..8 {
            put(&db, i, 64 << 10, false);
        }
        db.sync_wal().expect("sync_wal");
        db.close().expect("close 1");
    }
    let (wfs, watch) = WatchFs::wrap(Arc::new(fs.clone()));
    let db =
        Arc::new(Db::open(wfs, dir(), opts(256 * MIB)).unwrap_or_else(|e| panic!("open 2: {e}")));
    for i in 0..256 {
        put(&db, 1_000 + i, 256 << 10, false);
    }
    let segs = segments(&fs);
    let (tail, tail_len) = segs.last().cloned().expect("a tail");
    assert!(
        tail_len >= 64 * MIB,
        "test bug: the tail {tail} holds {tail_len} B"
    );
    let (r, o) = watch.verify(&db);
    let tail_read = o.bytes_read(|p| p.file_name().is_some_and(|n| n == tail.as_str()));
    eprintln!(
        "M1 tail: {tail} holds {tail_len} B; verify read {tail_read} B of it, {} WAL bytes in all",
        o.bytes_read(is_wal)
    );
    assert!(r.is_clean(), "the store verifies clean: {:?}", r.problems);
    assert_eq!(r.wal_records, 8, "the 8 synced records, none of the tail");
    assert!(
        tail_read <= 4096,
        "verify read {tail_read} B of the tail {tail} ({tail_len} B, nothing synced past its \
         header); at most its header"
    );
}

/// M1: a record larger than the scratch (3 MiB, among 128 KiB records in
/// the same segment) is read alone and charged at its size: the peak is
/// at least the record and at most the scratch plus it. Today the whole
/// 5 MiB segment is held.
#[test]
fn m1_record_larger_than_scratch_read_alone() {
    let fs = SimFs::new();
    let (wfs, watch) = WatchFs::wrap(Arc::new(fs.clone()));
    let db = Arc::new(Db::open(wfs, dir(), opts(4 * MIB)).unwrap_or_else(|e| panic!("open: {e}")));
    let mut n = 0u64;
    // 16 × 128 KiB = 2 MiB, then the 3 MiB record, in the first segment;
    // then more segments of 128 KiB records.
    for i in 0..16 {
        put(&db, i, 128 << 10, false);
        n += 1;
    }
    let big = put(&db, 100, 3 << 20, false);
    n += 1;
    for i in 200..240 {
        put(&db, i, 128 << 10, false);
        n += 1;
    }
    db.sync_wal().expect("sync_wal");
    let segs = segments(&fs);
    assert!(
        segs.len() >= 2 && segs.iter().any(|(_, l)| *l >= 5 * MIB),
        "test bug: a segment holds the 3 MiB record and 2 MiB beside it: {segs:?}"
    );
    let (r, o) = watch.verify(&db);
    let bound = SCRATCH_BYTES + big + SLACK;
    eprintln!(
        "M1 big record: segments {segs:?}; record {big} B; verify charge base {} peak {} \
         (delta {}) after {}; bound {bound}",
        o.base,
        o.peak,
        o.delta(),
        o.after
    );
    assert!(r.is_clean(), "the store verifies clean: {:?}", r.problems);
    assert_eq!(r.wal_records, n, "every record, the large one included");
    assert!(
        o.delta() >= big,
        "the {big} B record is charged at its size while held; verify charged {} B",
        o.delta()
    );
    assert!(
        o.delta() <= bound,
        "verify held {} B of background charge; at most the scratch ({SCRATCH_BYTES} B) plus \
         the largest record ({big} B) plus {SLACK} B. Segments: {segs:?}",
        o.delta()
    );
    assert_eq!(o.after, o.base, "verify released its charges");
}
