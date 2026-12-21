//! Slice IL7 (design 06 revision 7, §I.3.2 `fill_ck` and `fill_holes`,
//! L4, §I.8 IL7): a forward scan that finds its key page in the cache.
//!
//! The holes fixture (`tests/ilv_path_util::fx_holes`, `max_back` 4):
//!
//! ```text
//! K0 p0   e00 5,000 B: own pages 1, 2 (page 2 partial at 904)
//! K1 p3   head 904 (carried page 2), own pages 4, 5, 6; the last group
//!         e01 5,000 B: pages 2, 4      e05 5,000 B: pages 4, 5
//!         e09 2,000 B: pages 5, 6      e02-e04 tombstones (in the flushed form)
//! ```
//!
//! K1's key page is put in the cache by a cold `get` (of e00, inline,
//! which admits the key page alone; of e01 or e09, which also admit that
//! value's pages), then the scan's group-region reads are logged.
//!
//! - `nothing_read_when_every_needed_page_is_cached`: e09's pages cached;
//!   a scan from e06 needs only them: no read.
//! - `read_starts_at_the_first_missing_needed_page`: e01's pages (2, 4)
//!   cached; a scan from e02 needs pages 4, 5, 6: one read `[5, 7)`.
//! - `carried_page_no_needed_entry_touches_is_not_read`: only the key page
//!   cached; a scan from e02 needs pages 4-6 (page 2 holds only e01's
//!   bytes, before the seek): one read `[4, 7)`.
//! - `pre_seek_values_pages_are_not_read`: only the key page cached; a
//!   scan from e06 needs pages 5, 6: one read `[5, 7)`; pages 2 and 4
//!   (e01, e05) are not read.
//! - `holes_past_the_hint_are_filled_one_page_each`
//!   (`named::holes_past_hint`): `Db::scan(e02, None, 2)` needs e02-e04,
//!   all tombstones: nothing read; past the hint, e05's pages 4 and 5 are
//!   read one page each, hashed, admitted `Low`; the model's values.
//! - `flipped_hole_page_is_corruption_only_when_touched`: the same scan,
//!   with one byte flipped in hole page 2 (e01's, before the seek) or 6
//!   (e09's, past the scan): the model's answer; in page 4 (e05's):
//!   `Corruption`.
//! - `reverse_scans_and_shells_never_take_the_path`: with the key page
//!   cached, a reverse scan reads K1's group as a miss does (one span
//!   `[2, 7)`, then K0's `[0, 3)`), and a forward scan of the fixture held
//!   as a shell reads one span `[2, 7)`.
//!
//! Ambiguity (written down, not decided here): what a `prev` after a
//! `fill_ck` load does to the holes ("stepped back", §I.3.2) against "a
//! reverse scan ... fills as a miss does"; no test steps back.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ilv_scan_holes`.

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_path_util;
mod ilv_read_util;
mod ilv_util;
mod verify_util;

use ilv_path_util::*;

/// The holes fixture opened (flushed form, with tombstones), K1's key
/// page cached by a cold get of `prime`; then a forward `DbIter` scan from
/// `seek`, checked against the model: its group-region reads.
fn primed_scan(prime: usize, seek: usize, what: &str) -> Reads {
    let fx = fx_holes(true);
    let (db, log) = fx.open(|_| {});
    fx.cold_get(&db, &log, &gkey(1, prime), what);
    log.clear();
    let from = gkey(1, seek);
    let got = scan_fwd(&db, Some(&from)).unwrap_or_else(|e| panic!("{what}: scan: {e}"));
    assert!(
        got == model_from(&fx.model, Some(&from)),
        "{what}: the scan returns the model"
    );
    fx.group_reads(&log.take())
}

#[test]
fn nothing_read_when_every_needed_page_is_cached() {
    let reads = primed_scan(9, 6, "e09's pages cached, scan from e06");
    assert_eq!(reads, Vec::<(u32, u32)>::new(), "nothing is read");
}

#[test]
fn read_starts_at_the_first_missing_needed_page() {
    let reads = primed_scan(1, 2, "e01's pages cached, scan from e02");
    assert_eq!(
        reads,
        vec![(5, 2)],
        "one read from page 5 (page 4 is cached) to the group's end"
    );
}

#[test]
fn carried_page_no_needed_entry_touches_is_not_read() {
    let reads = primed_scan(0, 2, "key page cached, scan from e02");
    assert_eq!(
        reads,
        vec![(4, 3)],
        "one read from page 4; carried page 2 (only e01's, before the seek) is not read"
    );
}

#[test]
fn pre_seek_values_pages_are_not_read() {
    let reads = primed_scan(0, 6, "key page cached, scan from e06");
    assert_eq!(
        reads,
        vec![(5, 2)],
        "one read from page 5; pages 2 and 4 (e01's and e05's, before the seek) are not read"
    );
}

#[test]
fn holes_past_the_hint_are_filled_one_page_each() {
    ilv_path_util::named::holes_past_hint();
}

#[test]
fn flipped_hole_page_is_corruption_only_when_touched() {
    for (page, touched) in [(2usize, false), (6, false), (4, true)] {
        let what = format!("flipped byte in hole page {page}");
        let fx = fx_holes(true);
        edit_table(&fx.fs, |pages, _| pages[page][3000] ^= 0x10);
        let (db, log) = fx.open(|_| {});
        if let Some(c) = db.page_cache() {
            c.erase_files(&[fx.cache_id()]);
        }
        // K1's key page into the cache (e00 is inline: no value page is
        // verified or admitted).
        db.get(&gkey(1, 0))
            .unwrap_or_else(|e| panic!("{what}: prime get: {e}"));
        log.clear();
        let r = db.scan(&gkey(1, 2), None, 2);
        if touched {
            assert!(
                matches!(r, Err(Error::Corruption(_))),
                "{what}: e05 touches it: Corruption, got {:?}",
                r.map(|v| v.len())
            );
        } else {
            let want: Vec<(Vec<u8>, Vec<u8>)> = model_from(&fx.model, Some(&gkey(1, 2)))
                .into_iter()
                .take(2)
                .collect();
            let got =
                r.unwrap_or_else(|e| panic!("{what}: no entry the scan reaches touches it: {e}"));
            assert!(got == want, "{what}: the model's e05 and e06");
        }
    }
}

#[test]
fn reverse_scans_and_shells_never_take_the_path() {
    let what = "reverse, key page cached";
    let fx = fx_holes(true);
    let (db, log) = fx.open(|_| {});
    fx.cold_get(&db, &log, &gkey(1, 0), what);
    log.clear();
    let from = gkey(1, 15);
    let got = scan_rev(&db, Some(&from)).unwrap_or_else(|e| panic!("{what}: scan: {e}"));
    assert!(
        got == model_back(&fx.model, Some(&from)),
        "{what}: the reverse scan returns the model"
    );
    assert_eq!(
        fx.group_reads(&log.take()),
        vec![(2, 5), (0, 3)],
        "{what}: K1's group read as a miss (one span from carried page 2), then K0's"
    );
    drop(db);

    let what = "shell, key page cached";
    let fx = fx_holes(false);
    let (db, log) = fx.open_shell(|_| {});
    fx.cold_get(&db, &log, &gkey(1, 0), what);
    log.clear();
    let from = gkey(1, 6);
    let got = scan_fwd(&db, Some(&from)).unwrap_or_else(|e| panic!("{what}: scan: {e}"));
    assert!(
        got == model_from(&fx.model, Some(&from)),
        "{what}: the scan returns the model"
    );
    assert_eq!(
        fx.group_reads(&log.take()),
        vec![(2, 5)],
        "{what}: K1's group read as a miss (one span from carried page 2)"
    );
}
