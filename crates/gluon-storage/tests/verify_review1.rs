//! What a verify charges, reads and reports, besides the WAL
//! (`tests/verify_mem_wal.rs`) and `gluon-fsck`'s budget
//! (`tests/verify_fsck_budget.rs`):
//!
//! - **Decoded metadata:** a verify charges index level 0 as decoded
//!   (`Level0::memory_bytes`, as `Table2::open` does) and the decoded
//!   range-delete `FragList`, not twice the bytes of their pages. Keys that
//!   share a 1,000-byte prefix make the decoded structures far larger than
//!   their pages.
//! - **I/O class and charges:** verify's reads are background I/O, and its
//!   charges are seen, bounded and released (the named tests in
//!   `verify_mem_util/named.rs`, which `tests/verify_canary_review1.rs` plants
//!   bugs under).
//! - **Listing errors:** a listing error on `lost/` other than `NotFound` is a
//!   `Structure` problem naming the directory and the error; `NotFound`
//!   (no `lost/`) is none.
//!
//! The peak charge is sampled around every read the verify makes
//! (`verify_mem_util`'s module docs).

mod audit_util;
#[path = "verify_mem_util/named.rs"]
mod review1_named;
mod verify_mem_util;
mod verify_util;

use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimOp};
use gluon_storage::verify::{ProblemKind, SCRATCH_BYTES};
use gluon_storage::{Db, Options, WriteBatch};

use review1_named as named;
use verify_mem_util::WatchFs;
use verify_util::{arc, dir, fresh, open_rw, sim_tables};

// ───────────────────────────── decoded metadata ─────────────────────────────

/// The shared key prefix: 1,000 bytes.
const PREFIX: usize = 1_000;

/// Key `i`: [`PREFIX`] bytes of `'p'`, then `i` big-endian (1,008 bytes,
/// ascending in `i`).
fn long_key(i: u64) -> Vec<u8> {
    let mut k = vec![b'p'; PREFIX];
    k.extend_from_slice(&i.to_be_bytes());
    k
}

fn m2_opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 256 << 20;
    o.max_imms = 1;
    o.memory_budget = 1 << 30;
    o.wal_segment_bytes = 64 << 20;
    o.table_bytes = 256 << 20;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o
}

/// A store over a [`WatchFs`] holding one L0 table, written by `fill`
/// and flushed.
fn one_table(fill: impl FnOnce(&Db)) -> (SimFs, Arc<Db>, Arc<verify_mem_util::Watch>) {
    let fs = SimFs::new();
    let (wfs, watch) = WatchFs::wrap(arc(&fs));
    let db = Arc::new(Db::open(wfs, dir(), m2_opts()).unwrap_or_else(|e| panic!("open: {e}")));
    fill(&db);
    db.flush().unwrap_or_else(|e| panic!("flush: {e}"));
    let shape = db.shape();
    assert_eq!(
        shape.tables.iter().sum::<usize>(),
        1,
        "test bug: the store holds one table, its shape is {shape:?}"
    );
    (fs, db, watch)
}

/// A table of 200,000 keys sharing a 1,000-byte prefix (8-byte values), so
/// index level 0 outweighs the scratch plus twice the index pages: a verify
/// that charges only the pages fails whether or not the scratch counts in the
/// peak. Index level 0 holds each key page's last key whole: at least
/// `key_pages × (1,008 + 22)` bytes (the key, and its `ends`, `seqs`,
/// `pages`, `runs` and `fronts` columns), a lower bound of
/// `Level0::memory_bytes()`. While the key pages are checked against it,
/// the verify holds it beside its scratch, so the peak charge is at least
/// [`SCRATCH_BYTES`] plus that bound.
#[test]
fn m2_index_level0_charged_as_decoded() {
    const N: u64 = 200_000;
    let (fs, db, watch) = one_table(|db| {
        let mut b = WriteBatch::new();
        for i in 0..N {
            b.put(&long_key(i), &i.to_le_bytes());
            if b.len() >= 1_000 {
                db.write(&b, false).expect("write");
                b = WriteBatch::new();
            }
        }
        if !b.is_empty() {
            db.write(&b, false).expect("write");
        }
    });
    let t = sim_tables(&fs).pop().expect("one table");
    let f = &t.footer;
    let key_len = (PREFIX + 8) as u64;
    let level0_lb = u64::from(f.key_pages) * (key_len + 22);
    let meta_pages = u64::from(f.index_pages) + u64::from(f.rd.map_or(0, |r| r.pages));
    let (r, o) = watch.verify(&db);
    eprintln!(
        "level 0: {} key pages, {} index pages, {} pages in all; level 0 >= {level0_lb} B, \
         2 x index pages = {} B; verify charge: base {} peak {} (delta {}), after {}",
        f.key_pages,
        f.index_pages,
        t.pages(),
        2 * meta_pages * 4096,
        o.base,
        o.peak,
        o.delta(),
        o.after
    );
    assert!(r.is_clean(), "the table verifies clean: {:?}", r.problems);
    assert_eq!(r.tables, 1);
    assert!(
        level0_lb > 2 * meta_pages * 4096,
        "test bug: index level 0 ({level0_lb} B) must outweigh twice its pages \
         ({meta_pages} pages)"
    );
    assert!(
        o.delta() >= SCRATCH_BYTES + level0_lb,
        "verify's peak background charge is {} B above the {} B before it; it holds its \
         scratch ({SCRATCH_BYTES} B) and index level 0, at least {level0_lb} B ({} key pages \
         of {key_len}-byte keys), at once",
        o.delta(),
        o.base,
        f.key_pages
    );
    assert_eq!(o.after, o.base, "verify released its charges");
}

/// The section stores its keys whole, so twice its pages already covers the
/// decoded list; this pins the charge: 4,000 range deletes `[key(2i), key(2i +
/// 1))`, keys sharing a 1,000-byte prefix, over an older table holding the
/// keys `key(2i)` (so the flush keeps the tombstones). The decoded `FragList`
/// of a table holds at least each fragment's start key whole, `fragments ×
/// 1,008` bytes, beside the scratch while that table is checked.
#[test]
fn m2_range_del_frags_charged_as_decoded() {
    const K: u64 = 4_000;
    let fs = SimFs::new();
    let (wfs, watch) = WatchFs::wrap(arc(&fs));
    // No compaction: it would apply the tombstones and drop them.
    let mut o = m2_opts();
    o.l0_compaction_trigger = 1_000;
    o.l0_stop_trigger = 1_000;
    let db = Arc::new(Db::open(wfs, dir(), o).unwrap_or_else(|e| panic!("open: {e}")));
    let mut b = WriteBatch::new();
    for i in 0..K {
        b.put(&long_key(2 * i), b"v");
    }
    db.write(&b, false).expect("write");
    db.flush().expect("flush 1");
    for i in 0..K {
        db.delete_range(&long_key(2 * i), Some(&long_key(2 * i + 1)))
            .expect("delete_range");
    }
    db.flush().expect("flush 2");
    let ts = sim_tables(&fs);
    let (frags, pages) = ts
        .iter()
        .filter_map(|t| t.footer.rd)
        .map(|rd| (u64::from(rd.fragments), u64::from(rd.pages)))
        .max()
        .unwrap_or_else(|| {
            panic!(
                "test bug: no table has a range-delete section ({} tables)",
                ts.len()
            )
        });
    let all: u64 = ts
        .iter()
        .filter_map(|t| t.footer.rd)
        .map(|rd| u64::from(rd.fragments))
        .sum();
    assert_eq!(all, K, "test bug: one fragment per range delete");
    let frags_lb = frags * (PREFIX as u64 + 8);
    let (r, o) = watch.verify(&db);
    eprintln!(
        "frags: {} tables; the largest section holds {frags} fragments in {pages} pages; \
         FragList >= {frags_lb} B, 2 x pages = {} B; verify charge: base {} peak {} (delta {}), \
         after {}",
        ts.len(),
        2 * pages * 4096,
        o.base,
        o.peak,
        o.delta(),
        o.after
    );
    assert!(r.is_clean(), "the store verifies clean: {:?}", r.problems);
    assert!(
        o.delta() >= SCRATCH_BYTES + frags_lb,
        "verify's peak background charge is {} B above the {} B before it; it holds its \
         scratch ({SCRATCH_BYTES} B) and a decoded FragList, at least {frags_lb} B ({frags} \
         fragments of {}-byte keys), at once",
        o.delta(),
        o.base,
        PREFIX + 8
    );
    assert_eq!(o.after, o.base, "verify released its charges");
}

// ───────────────────────────── I/O class and charges ─────────────────────────────

#[test]
fn l2_reads_are_background() {
    named::reads_are_background();
}

#[test]
fn l2_charge_observed() {
    named::charge_observed();
}

// ───────────────────────────── listing errors ─────────────────────────────

fn is_lost(p: &Path) -> bool {
    p.file_name().is_some_and(|n| n == "lost")
}

/// Listing `lost/` fails with an error other than `NotFound`: one
/// `Structure` problem whose detail names the directory and the error.
#[test]
fn l3_lost_listing_error_is_structure() {
    let fs = fresh();
    let db = open_rw(&fs);
    let fired = fs.faults_fired();
    fs.fail_next(
        SimOp::List,
        is_lost,
        std::io::ErrorKind::PermissionDenied,
        1,
    );
    let r = db
        .verify()
        .unwrap_or_else(|e| panic!("verify returned Err: {e}"));
    assert_eq!(
        fs.faults_fired() - fired,
        1,
        "test bug: verify did not list lost/ (report {r:?})"
    );
    fs.clear_faults();
    let hits: Vec<_> = r
        .problems
        .iter()
        .filter(|p| {
            p.kind == ProblemKind::Structure
                && p.detail.contains("/db/lost")
                && p.detail.contains("simulated List failure")
        })
        .collect();
    assert_eq!(
        hits.len(),
        1,
        "listing lost/ failed (PermissionDenied): want one Structure problem naming /db/lost \
         and the error in its detail; problems_total {}, problems {:?}",
        r.problems_total,
        r.problems
    );
    assert_eq!(
        r.problems_total, 1,
        "the listing error is the only problem: {:?}",
        r.problems
    );
    assert!(!r.is_clean());
    // Reported, not raised: the store stays usable.
    db.put(b"after-verify", b"v")
        .unwrap_or_else(|e| panic!("a write after verify: {e}"));
    db.close()
        .unwrap_or_else(|e| panic!("close after verify: {e}"));
}

/// `NotFound` on `lost/` (a store with no `lost/`) is not a problem.
#[test]
fn l3_lost_not_found_is_clean() {
    let fs = fresh();
    let db = open_rw(&fs);
    let fired = fs.faults_fired();
    fs.fail_next(SimOp::List, is_lost, std::io::ErrorKind::NotFound, 1);
    let r = db
        .verify()
        .unwrap_or_else(|e| panic!("verify returned Err: {e}"));
    assert_eq!(
        fs.faults_fired() - fired,
        1,
        "test bug: verify did not list lost/"
    );
    fs.clear_faults();
    assert!(r.is_clean(), "NotFound on lost/: {:?}", r.problems);
    assert!(r.lost.is_empty());
}
