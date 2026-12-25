//! **A key page is verified in full once per page's bytes.** The table keeps,
//! for each key page, the checksum of the bytes that last passed the full
//! check; a later read of bytes with the same checksum runs an identity check
//! only.
//!
//! - **Full check once** ([`the_first_read_runs_the_full_check_then_identity`],
//!   [`a_scan_records_the_pages_its_gets_then_reread`]): the first read of a
//!   key page runs the full check; later reads of the same bytes run the checksum
//!   and the header only. Observed through `table2::key_page_checks()`
//!   (`full`, `identity`), on this thread. A scan's verification records too.
//! - **Forged after a good read**
//!   ([`a_forged_page_after_a_good_read_is_corruption`]): a checksum-valid
//!   forgery swapped in after a good read is `Corruption` (its checksum is
//!   not the recorded one), twice; with the bytes restored the key reads
//!   right. A flipped bit after a good read is `Corruption` (the checksum):
//!   [`a_flip_after_a_good_read_is_corruption`].
//! - **Charge** ([`the_column_costs_8_bytes_per_key_page`]): the table's
//!   `resident_bytes()` and the store's `metadata.live` are exactly the pinned
//!   base figures plus 8 B per key page; `metadata.live` also gains 16 B per
//!   table, the column's handle in `Level0`, charged through `TABLE_OVERHEAD`,
//!   and the size of the handle structs beyond the base figure
//!   ([`TABLE_OVERHEAD_GROWTH`]). A table reloaded after eviction starts
//!   unrecorded ([`a_table_reloaded_after_eviction_starts_unrecorded`], at
//!   table level: a second `Table2::open` of the file).
//! - **Canaries** (`getpath_canary.rs`): recording after the checksum, before the full
//!   check (`forged_pages_fail_every_time`), and trusting the trailer
//!   without computing it (`a_flip_after_a_good_read_is_corruption`).
//!
//! # Notes
//!
//! - `key_page_checks()` counts key pages only (index and run pages are
//!   verified as before and not split); both kinds still count in
//!   `page_checks()`, so the tests that count one verification per page read
//!   keep their numbers.
//! - The split is asserted on single-page reads (an inline store). Key
//!   pages read with their run (whole-group reads) are checked for their
//!   answers only.
//!
//! # Other tests the 8 B per key page moves
//!
//! None hard-codes a table's resident bytes. These compare the metadata
//! charge with `Table2::resident_bytes()` (so they move with it, provided
//! the column is counted in `Level0::memory_bytes`): `g3c_budget`
//! (`check_metadata`), `memory_budget_accounting` (`metadata_matches`),
//! `g3c_review` (each table's `m(t)`), `g3a_review`
//! (`resident_bytes_covers_what_open_keeps`: at most twice what `open`
//! allocated). `table_cache_metadata` and `memory_budget_*` measure totals with
//! the same store before asserting ratios. Only this file's golden numbers pin
//! the 8 B.
//!
//! Run: `cargo test -p gluon-storage --release --test getpath_verified`.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;
mod getpath_util;

use std::sync::Arc;

use gluon_storage::fs::Fs;
use gluon_storage::key::MAX_SEQ;
use gluon_storage::table2::{KeyPageChecks, key_page_checks, page_checks};

use getcpu_util::DropCache;
use getpath_util::named::{self, cache_off, expect_corruption, expect_value, key_in, v_store};
use getpath_util::{FORGES, PathStore, forge_somewhere, on_fresh_thread, show};

/// The checks `f` runs on this thread: `(full, identity, page_checks)`.
fn checks_of<R>(f: impl FnOnce() -> R) -> (u64, u64, u64, R) {
    let (a, pa) = (key_page_checks(), page_checks());
    let r = f();
    let (b, pb) = (key_page_checks(), page_checks());
    (b.full - a.full, b.identity - a.identity, pb - pa, r)
}

#[test]
fn key_page_checks_start_at_zero_on_a_fresh_thread() {
    let c = on_fresh_thread(key_page_checks);
    assert_eq!(c, KeyPageChecks::default());
}

/// Table level, the cache off (`DropCache`): for every group of an inline
/// store, the first `get` of a key on its key page runs one full check,
/// the next two `get`s of keys on it (the same key, then another) one
/// identity check each; every `get` counts one in `page_checks`; every
/// answer is the model's.
#[test]
fn the_first_read_runs_the_full_check_then_identity() {
    let s = v_store();
    on_fresh_thread(|| {
        let t = &s.live.table;
        let mut cache = DropCache::default();
        let mut out = Vec::new();
        for o in 0..s.geo.groups() {
            let keys = s.live_keys_of(o);
            if keys.is_empty() {
                continue;
            }
            let k2 = keys.last().unwrap();
            for (pass, k) in [(0, &keys[0]), (1, &keys[0]), (2, k2)] {
                let ctx = format!("group {o}, pass {pass}, get {}", show(k));
                let (full, ident, pc, r) =
                    checks_of(|| t.get_value_gap(k, MAX_SEQ, &mut cache, &mut out, 1));
                let f = r.unwrap_or_else(|e| panic!("{ctx}: {e}"));
                assert!(
                    f.is_some() && Some(&out) == s.model.get(k),
                    "{ctx}: a wrong answer"
                );
                let want = if pass == 0 { (1, 0) } else { (0, 1) };
                assert_eq!(
                    (full, ident),
                    want,
                    "{ctx}: (full, identity) key-page checks"
                );
                assert_eq!(pc, 1, "{ctx}: page_checks");
            }
        }
    });
}

/// Engine, the cache off: a full scan verifies every key page (full
/// checks); the `get`s that follow, one per group, re-read each key page
/// and run identity checks only, with the model's answers.
#[test]
fn a_scan_records_the_pages_its_gets_then_reread() {
    let s = v_store();
    on_fresh_thread(|| {
        let (db, _swap) = s.open(cache_off(), "scan then gets");
        let (full, _, _, got) = checks_of(|| db.scan(b"", None, usize::MAX).unwrap());
        assert_eq!(got.len(), s.model.len(), "the scan: a wrong count");
        assert!(
            full >= u64::from(s.geo.groups()),
            "the scan ran {full} full checks for {} key pages",
            s.geo.groups()
        );
        let mut gets = 0u64;
        let (full, ident, _, ()) = checks_of(|| {
            for o in 0..s.geo.groups() {
                let keys = s.live_keys_of(o);
                if let Some(k) = keys.first() {
                    expect_value(&s, &db, k, &format!("group {o}"));
                    gets += 1;
                }
            }
        });
        assert_eq!(
            (full, ident),
            (0, gets),
            "{gets} gets of pages the scan verified: (full, identity) checks"
        );
        db.close().unwrap();
    });
}

/// Engine, the cache off: after a good read of a key page (two, so the
/// second ran the identity check), each forgery of [`FORGES`] and a
/// resealed tag flip are swapped in: `Corruption` twice; restored, the key
/// reads right.
#[test]
fn a_forged_page_after_a_good_read_is_corruption() {
    let s = v_store();
    for (n, f) in FORGES.into_iter().enumerate() {
        let (o, bad) = forge_somewhere(&s, 9 + 4 * n as u32, f);
        let p = s.key_page(o);
        let ctx = format!("{}: {f:?} on key page {p} after a good read", s.name);
        let (db, swap) = s.open(cache_off(), &ctx);
        let k = key_in(&s, o);
        expect_value(&s, &db, &k, &format!("{ctx}: the good read"));
        expect_value(&s, &db, &k, &format!("{ctx}: a second good read"));
        swap.set_page(&s.path, p, &bad);
        for pass in 0..2 {
            expect_corruption(&db, &k, &format!("{ctx}, pass {pass}"));
        }
        swap.restore_page(&s.path, p);
        expect_value(&s, &db, &k, &format!("{ctx}: restored"));
        db.close().unwrap();
    }
}

#[test]
fn a_flip_after_a_good_read_is_corruption() {
    named::a_flip_after_a_good_read_is_corruption();
}

#[test]
fn forged_pages_fail_every_time() {
    named::forged_pages_fail_every_time();
}

/// `Table2::resident_bytes()` of [`v_store`]'s table without the verified
/// column: the base figure.
const MAIN_RESIDENT_BYTES: u64 = 12_153;
/// `memory_usage().metadata.live` of [`v_store`] opened with the cache off, its
/// table loaded, without the verified column: the base figure.
const MAIN_METADATA_LIVE: u64 = 17_308;
/// The column's handle in `Level0` (a `Box<[AtomicU64]>`, 16 B), charged
/// once per table through `TABLE_OVERHEAD`: in `metadata.live`, not in
/// `resident_bytes()`.
const COLUMN_HANDLE: u64 = 16;
/// `TABLE_OVERHEAD` is crate private, so its growth beyond the base figure is
/// stated here by its parts. The first: the footer's and the manifest's
/// range-tombstone fields (`Footer::rd`, `Table2::range_dels`, `TableMeta::rd`)
/// take `size_of::<LoadedTable>()` from 656 B to 712 B and
/// `size_of::<TableHandle>()` from 160 B to 200 B.
const LOADED_TABLE_GROWTH: u64 = 712 - 656;
const TABLE_HANDLE_GROWTH: u64 = 200 - 160;
/// The interleaved layout's part of `size_of::<LoadedTable>()`: the footer's
/// `ilv_map_pages: u32` (`Footer` goes from 56 B of fields under 8 B to 60,
/// padded to 64: +8 B) and level 0's offsets column, one `Vec<u32>` handle like
/// its other columns (+24 B; empty, so 0 B of capacity, on this runs table).
/// `TableHandle` does not change.
const IL2_LOADED_TABLE_GROWTH: u64 = 8 + 24;
/// The footer's codec fields: `codec: FooterCodec` (`dicts: Vec<DictEntry>` 24
/// B, `packed_raw_bytes` 8 B, `dict_first` and `dict_pages` 4 B each,
/// `codec_mask` 1 B: 41 B, padded to 48), so `size_of::<LoadedTable>()` grows
/// by 48 B.
const CB_LOADED_TABLE_GROWTH: u64 = 48;
/// The table's dictionary handle in `LoadedTable`, an
/// `OnceLock<Box<TableDicts>>` (the `Box` pointer and the `OnceLock`'s state,
/// padded: 16 B).
const OPT1_LOADED_TABLE_GROWTH: u64 = 16;
/// The footer's `form: FooterForm`, how a compaction wrote the table (`id: u64`
/// and `settled: bool`, padded: 16 B).
const FORM_LOADED_TABLE_GROWTH: u64 = 16;
/// The charge's `shell: bool` (`MetaCharge`, in `LoadedTable`), whether its
/// bytes count as a shell's, padded: 8 B.
const SHELL_LOADED_TABLE_GROWTH: u64 = 8;
const TABLE_OVERHEAD_GROWTH: u64 = LOADED_TABLE_GROWTH
    + TABLE_HANDLE_GROWTH
    + IL2_LOADED_TABLE_GROWTH
    + CB_LOADED_TABLE_GROWTH
    + OPT1_LOADED_TABLE_GROWTH
    + FORM_LOADED_TABLE_GROWTH
    + SHELL_LOADED_TABLE_GROWTH;
/// The filter pages inside both base figures, at 10,000 millibits per key. The
/// store is built by a flush, which takes the default density, so the figures
/// are compared without the filter pages: this test is about the column, not
/// the filter.
const MAIN_FILTER_BYTES: u64 = 4096;

/// The resident filter pages of [`v_store`]'s table.
fn filter_bytes(s: &PathStore) -> u64 {
    let f = s.live.table.footer();
    u64::from(f.filter_planes) * u64::from(f.filter_pages_per_plane) * 4096
}

#[test]
fn the_column_costs_8_bytes_per_key_page() {
    let s = v_store();
    let kp = u64::from(s.live.table.footer().key_pages);
    assert_eq!(kp, u64::from(s.geo.groups()), "test bug: key pages");
    // The filter's pages, at whatever density the default is, in place of the
    // base figure's.
    let fb = filter_bytes(&s);
    let r = s.live.table.resident_bytes() - fb + MAIN_FILTER_BYTES;
    assert_eq!(
        r,
        MAIN_RESIDENT_BYTES + 8 * kp,
        "resident_bytes: the base {MAIN_RESIDENT_BYTES} B plus 8 B for each of {kp} key pages \
         (got {r}, {} B more than the base)",
        r as i64 - MAIN_RESIDENT_BYTES as i64
    );
    let (db, _swap) = s.open(cache_off(), "charge");
    let m = db.memory_usage().metadata.live - fb + MAIN_FILTER_BYTES;
    assert_eq!(
        m,
        MAIN_METADATA_LIVE + TABLE_OVERHEAD_GROWTH + 8 * kp + COLUMN_HANDLE,
        "metadata.live: the base {MAIN_METADATA_LIVE} B plus {TABLE_OVERHEAD_GROWTH} B of \
         TABLE_OVERHEAD growth (range-tombstone fields, get map, footer codec fields, 48 B, the \
         dictionary handle, 16 B, the footer's `form`, 16 B, and the charge's `shell`, 8 B) plus 8 B for each of {kp} \
         key pages plus \
         {COLUMN_HANDLE} B for the table's column handle (got {m}, {} B more than the base)",
        m as i64 - MAIN_METADATA_LIVE as i64
    );
    db.close().unwrap();
}

/// A table opened again (as the table cache does after evicting it)
/// starts unrecorded: key pages recorded in one `Table2` of the file run
/// the full check on their first read through a second `Table2` of the
/// same file, then identity checks; the first instance keeps its record.
///
/// The engine's own eviction is not driven here: table metadata is pinned
/// while it fits the metadata share (at least 16 MiB), so evicting a
/// table's `Level0` takes more metadata than a Small test builds. A
/// reloaded table is a new `Table2::open`, which this test exercises.
#[test]
fn a_table_reloaded_after_eviction_starts_unrecorded() {
    let s = v_store();
    on_fresh_thread(|| {
        let fs: Arc<dyn Fs> = Arc::new(s.sim.clone());
        let again = g3c_util::assert_store_v2(&fs, "reload")
            .pop()
            .expect("one table")
            .table;
        let mut cache = DropCache::default();
        let mut out = Vec::new();
        for o in [0, s.geo.groups() / 2, s.geo.groups() - 1] {
            let keys = s.live_keys_of(o);
            let Some(k) = keys.first() else { continue };
            for (name, t, want) in [
                ("first instance", &s.live.table, (1, 0)),
                ("first instance again", &s.live.table, (0, 1)),
                ("reloaded", &again, (1, 0)),
                ("reloaded again", &again, (0, 1)),
                ("first instance after the reload", &s.live.table, (0, 1)),
            ] {
                let ctx = format!("group {o}, {name}, get {}", show(k));
                let (full, ident, _, r) =
                    checks_of(|| t.get_value_gap(k, MAX_SEQ, &mut cache, &mut out, 1));
                let f = r.unwrap_or_else(|e| panic!("{ctx}: {e}"));
                assert!(
                    f.is_some() && Some(&out) == s.model.get(k),
                    "{ctx}: a wrong answer"
                );
                assert_eq!(
                    (full, ident),
                    want,
                    "{ctx}: (full, identity) key-page checks"
                );
            }
        }
    });
}
