//! How frames read on a shell are verified, through the block cache.
//!
//! - **First read:** a frame on a shell whose bytes are bad is `Corruption` on the
//!   first read that brings it in: a flipped bit, and a header that says something
//!   wrong under a right checksum. A repeat get fails again; a good get on another
//!   table answers.
//! - **Evicted, then read again:** a frame that left the block cache is checked again
//!   when read again: bytes forged while it was out are `Corruption`. The verified
//!   state does not outlive the cached bytes it covers.
//! - **Cache hit:** a get that the block cache answers runs no check (`page_checks`
//!   unchanged) and reads no page.
//!
//! Every table of the fixture is a shell (a 1-byte metadata share), so the reads go
//! through a shell's walk. The bad bytes are overlaid on reads through the wrapper
//! (`LogFs::patch`); the files are unchanged.
//!
//! Run: `cargo test -p gluon-storage --release --test meta_verify_once`.

mod meta_util;

use gluon_storage::Db;
use gluon_storage::fs::Fs;
use gluon_storage::table_base::counters::page_checks;
use gluon_storage::table_base::pages::{PAGE_SIZE, PageBuf};
use gluon_storage::table_cache::TableForm;

use meta_util::*;

/// Page `p` of table `t`'s file in `fs`.
fn page_of(fs: &dyn Fs, t: &TableInfo, p: u32) -> PageBuf {
    let f = fs.open(&t.path).unwrap();
    let mut b = [0u8; PAGE_SIZE];
    f.read_exact_at(u64::from(p) * PS, &mut b).unwrap();
    b
}

/// The fixture opened with every table a shell.
fn open_shells(cache: Cache) -> (&'static Store, Db, LogFs) {
    let s = small();
    let (db, fs) = s.open(Share::Bytes(1), cache);
    // Load every table (each as a shell).
    db.check_table_cache().unwrap();
    let charges = db.table_charges();
    assert!(
        !charges.is_empty() && charges.iter().all(|c| c.form == TableForm::Shell),
        "fixture: not every table is a shell: {:?}",
        charges.iter().map(|c| c.form).collect::<Vec<_>>()
    );
    (s, db, fs)
}

/// A present key of `t` (a table with a two-level index), and its index.
fn key_in_table(s: &Store, t: &TableInfo) -> u64 {
    let (lo, hi) = s.range_of(t);
    (lo..hi)
        .find(|&i| !s.deleted(i))
        .unwrap_or_else(|| panic!("fixture: no present key in table {}", t.number))
}

/// The table under test: the first with a two-level index.
fn target(s: &Store) -> &TableInfo {
    s.tables
        .iter()
        .find(|t| t.index_levels >= 2)
        .expect("fixture: a table with two index levels")
}

/// The first page of each read of table `t`'s frames in `reads`.
fn frame_reads(t: &TableInfo, reads: &[Read]) -> Vec<u32> {
    reads
        .iter()
        .filter(|r| r.table == t.number && r.offset / PS < u64::from(t.frame_pages))
        .map(|r| (r.offset / PS) as u32)
        .collect()
}

/// The frame a get of key `i` reads, found with the cache off.
fn frame_of(s: &Store, t: &TableInfo, i: u64) -> u32 {
    let (db, fs) = s.open(Share::Bytes(1), Cache::Off);
    fs.set_logging(true);
    let m = fs.mark();
    get_ok(s, &db, i, "find the frame");
    let pages = frame_reads(t, &fs.since(m));
    db.close().unwrap();
    assert_eq!(pages.len(), 1, "fixture: key {i} reads frames {pages:?}");
    pages[0]
}

/// The last two bytes of a frame's header are 0.
const H_ZERO: usize = 14;

/// Page `p` of `t` with a field of its frame's header changed and sealed anew:
/// checksum-valid, but the header is wrong.
fn forged(s: &Store, t: &TableInfo, p: u32) -> Vec<u8> {
    let mut page = page_of(&s.sim, t, p);
    page[H_ZERO] = 1;
    let seed = t.identity.seed() ^ (u64::from(p) * PS / 16);
    let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&page[8..], seed);
    page[..8].copy_from_slice(&sum.to_le_bytes());
    page.to_vec()
}

/// Frame `p` of `t` with one bit of its payload flipped: its checksum fails.
fn flipped(s: &Store, t: &TableInfo, p: u32) -> Vec<u8> {
    let mut page = page_of(&s.sim, t, p);
    page[0x100] ^= 0x10;
    page.to_vec()
}

/// A present key of a table other than `t`.
fn key_elsewhere(s: &Store, t: &TableInfo) -> u64 {
    let other = s
        .tables
        .iter()
        .find(|o| o.number != t.number)
        .expect("fixture: a second table");
    key_in_table(s, other)
}

/// The page checks `f` runs on this thread.
fn checks_of(f: impl FnOnce()) -> u64 {
    let before = page_checks();
    f();
    page_checks() - before
}

fn first_read_is_corruption(bad: fn(&Store, &TableInfo, u32) -> Vec<u8>, what: &str) {
    let s = small();
    let t = target(s);
    let i = key_in_table(s, t);
    let p = frame_of(s, t, i);
    for cache in CACHES {
        let ctx = format!("{what} frame {p} of shell {}, cache {cache:?}", t.number);
        let (s, db, fs) = open_shells(cache);
        fs.patch(t.number, p, &bad(s, t, p));
        let k = s.key(i);
        for round in 0..2 {
            let r = db.get(&k);
            assert!(
                is_corruption(&r),
                "{ctx}: get {} (round {round}): {r:?}, want Corruption",
                show(&k)
            );
        }
        get_ok(s, &db, key_elsewhere(s, t), &ctx);
        db.close().unwrap();
    }
}

#[test]
fn a_flipped_frame_on_a_shell_is_corruption_on_first_read() {
    first_read_is_corruption(flipped, "flipped");
}

#[test]
fn a_forged_frame_on_a_shell_is_corruption_on_first_read() {
    first_read_is_corruption(
        forged,
        "forged (checksum-valid, a byte that is always 0 set)",
    );
}

#[test]
fn a_frame_read_again_after_eviction_is_checked_again() {
    let s = small();
    let t = target(s);
    let i = key_in_table(s, t);
    let p = frame_of(s, t, i);
    let ctx = format!("frame {p} of shell {}", t.number);
    // 64 pages: the gets below push the page out.
    let (s, db, fs) = open_shells(Cache::Cold);
    fs.set_logging(true);
    get_ok(s, &db, i, &ctx);
    // Evict: gets of keys elsewhere read far more than 64 pages.
    let (lo, hi) = s.range_of(t);
    let others: Vec<u64> = uniform(s, 7, 2_000)
        .into_iter()
        .filter(|&j| j < lo || j >= hi)
        .collect();
    for &j in &others {
        get_ok(s, &db, j, &ctx);
    }
    let m = fs.mark();
    let again = checks_of(|| get_ok(s, &db, i, &ctx));
    let read: u64 = fs.since(m).iter().map(|r| r.len / PS).sum();
    assert_eq!(
        frame_reads(t, &fs.since(m)),
        vec![p],
        "{ctx}: the page was not evicted (no read of it)"
    );
    assert_eq!(
        again, read,
        "{ctx}: read again after eviction: checks of {read} pages"
    );
    // Evict again, then forge the bytes while the page is out: the next
    // read must not trust them.
    for &j in &others {
        get_ok(s, &db, j, &ctx);
    }
    fs.patch(t.number, p, &forged(s, t, p));
    let r = db.get(&s.key(i));
    assert!(
        is_corruption(&r),
        "{ctx}: forged while evicted: get: {r:?}, want Corruption"
    );
    db.close().unwrap();
}

#[test]
fn a_cache_hit_on_a_shell_frame_runs_no_check() {
    let s = small();
    let t = target(s);
    let i = key_in_table(s, t);
    let p = frame_of(s, t, i);
    let ctx = format!("frame {p} of shell {}", t.number);
    let (s, db, fs) = open_shells(Cache::Warm);
    fs.set_logging(true);
    let miss = checks_of(|| get_ok(s, &db, i, &ctx));
    assert!(miss > 0, "{ctx}: the first get checked nothing");
    for round in 0..3 {
        let m = fs.mark();
        let hit = checks_of(|| get_ok(s, &db, i, &ctx));
        assert_eq!(
            fs.since(m).len(),
            0,
            "{ctx}: hit {round}: the get read the file"
        );
        assert_eq!(hit, 0, "{ctx}: hit {round}: page checks");
    }
    db.close().unwrap();
}
