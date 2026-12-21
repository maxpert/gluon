//! Slice IL6 (design 06 revision 7, §I.3.2, §I.4.3, §I.8 IL6): the reads
//! of scans over ILV tables.
//!
//! - `forward_scan_reads_spans_from_the_carried_page`: the uniform
//!   fixture (`tests/ilv_path_util`, 30 groups, every range after the
//!   first continuing the page before its key page), no block cache: a
//!   full forward `DbIter` scan makes exactly the reads of slice 041's
//!   adaptive rule (1 group, then twice as many, at most 64 pages of
//!   groups), each one contiguous span from its first group's carried page
//!   (level 0's walk) through its last group's own pages: `(0, 6)`,
//!   `(5, 11)`, `(15, 21)`, ... No carried page is read apart.
//! - `reverse_scan_reads_spans_from_the_carried_page`: the same, in
//!   reverse from the last key (each read one ascending block ending at
//!   the group needed, slice 048b R4).
//! - `shell_reads_its_carried_page_apart_and_counts_it`: the uniform
//!   fixture with 600 groups (several index pages) held as a shell, no
//!   block cache: a full forward scan reads some carried pages apart (a
//!   span that starts where level 0's walk cannot see back); each such
//!   read is one page, and `table2::ilv_carried_reads_apart` counts
//!   exactly those reads. The same store held Full reads none apart.
//! - `compaction_input_checks_i6_at_a_span_start`: a compaction input
//!   (direct 64-page spans) whose second span's first group (K12) starts
//!   one byte before the end of the range before it (I6), every page
//!   passing its page-in rules: `compact_all` is `Corruption`, writes no
//!   output and isolates the table (IL4's check, kept under span reads that
//!   start at the carried page).
//! - `user_iterator_holds_no_copy_of_a_group`: the uniform fixture, every
//!   page cached: after a `seek` to a value that crosses two value pages,
//!   the iterator's metadata charge is at most a runs-table iterator's on
//!   the same entries plus §I.4.3's per-iterator ILV items (memo 2 × 32 B,
//!   hole mask 8 B, seek key 1,024 B, carried-page buffer 4,096 B): the
//!   `ilv` copy of a group's covered pages is gone.
//!
//! Ambiguity (written down, not decided here): whether the carried page
//! counts toward a span's 64 pages. The fixtures make both readings give
//! the same spans (5- and 6-page groups: 12 groups are 60 or 61 pages, 13
//! are 65 or more).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ilv_scan_reads`.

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

use gluon_storage::IterOptions;
use ilv_path_util::*;

#[test]
fn forward_scan_reads_spans_from_the_carried_page() {
    let fx = fx_uniform(30, false);
    let want = fx.forward_reads(0);
    assert_eq!(
        &want[..3],
        &[(0, 6), (5, 11), (15, 21)],
        "test bug: the first spans"
    );
    let (db, log) = fx.open(|o| o.block_cache_bytes = 0);
    let got = scan_fwd(&db, None).unwrap_or_else(|e| panic!("scan: {e}"));
    assert!(
        got == model_from(&fx.model, None),
        "the scan returns the model"
    );
    let reads = fx.group_reads(&log.take());
    assert_eq!(
        reads, want,
        "a forward scan's reads: one span per read, each from its first group's carried page"
    );
}

#[test]
fn reverse_scan_reads_spans_from_the_carried_page() {
    let fx = fx_uniform(30, false);
    let want = fx.reverse_reads(29);
    assert_eq!(
        &want[..2],
        &[(145, 6), (135, 11)],
        "test bug: the first reverse spans"
    );
    let (db, log) = fx.open(|o| o.block_cache_bytes = 0);
    let got = scan_rev(&db, None).unwrap_or_else(|e| panic!("reverse scan: {e}"));
    assert!(
        got == model_back(&fx.model, None),
        "the reverse scan returns the model"
    );
    let reads = fx.group_reads(&log.take());
    assert_eq!(
        reads, want,
        "a reverse scan's reads: one span per read, each from its first group's carried page"
    );
}

#[test]
fn shell_reads_its_carried_page_apart_and_counts_it() {
    let fx = fx_uniform(600, true);
    assert!(
        fx.t.index_pages().len() >= 3,
        "fixture: an index of several pages (a root and leaves): {:?}",
        fx.t.index_pages()
    );
    let one_page = |r: &Reads| r.iter().filter(|x| x.1 == 1).count() as u64;
    {
        let (db, log) = fx.open_shell(|o| o.block_cache_bytes = 0);
        let c0 = gluon_storage::table2::ilv_carried_reads_apart();
        let got = scan_fwd(&db, None).unwrap_or_else(|e| panic!("shell scan: {e}"));
        let counted = gluon_storage::table2::ilv_carried_reads_apart() - c0;
        assert!(
            got == model_from(&fx.model, None),
            "the shell scan returns the model"
        );
        let reads = fx.group_reads(&log.take());
        let apart = one_page(&reads);
        assert!(
            apart > 0,
            "fixture: a shell scan crossing index pages reads some carried page apart"
        );
        assert_eq!(
            counted, apart,
            "each carried page read apart (a one-page read of the group region) is counted"
        );
        for &(p, _) in reads.iter().filter(|x| x.1 == 1) {
            assert!(
                !fx.is_key_page(p),
                "a one-page read of key page {p}: only carried pages are read apart"
            );
        }
    }
    let (db, log) = fx.open(|o| o.block_cache_bytes = 0);
    let c0 = gluon_storage::table2::ilv_carried_reads_apart();
    let got = scan_fwd(&db, None).unwrap_or_else(|e| panic!("full scan: {e}"));
    let counted = gluon_storage::table2::ilv_carried_reads_apart() - c0;
    assert!(
        got == model_from(&fx.model, None),
        "the scan returns the model"
    );
    let reads = fx.group_reads(&log.take());
    assert_eq!(
        (counted, one_page(&reads)),
        (0, 0),
        "a Full table's spans start at the carried page: none is read apart"
    );
}

#[test]
fn compaction_input_checks_i6_at_a_span_start() {
    let what = "I6 at the second span's first group";
    let fx = fx_uniform(30, false);
    // Direct spans: G0..G11 (61 pages), then G12.. from G11's last page.
    let k12 = fx.page_of(12) as usize;
    assert_eq!(k12, 61, "{what}: fixture: K12 is page 61");
    assert_eq!(
        fx.span(12, 23),
        (60, 61),
        "{what}: fixture: the second span starts at K12's carried page"
    );
    edit_table(&fx.fs, |pages, seed| {
        let b = &mut pages[k12];
        let le16 = |b: &PageBuf, at: usize| usize::from(u16::from_le_bytes([b[at], b[at + 1]]));
        let at = le16(b, 0x2C) + 4 * le16(b, 0x04) + 4;
        assert_eq!(le16(b, at), 1200, "{what}: fixture: K12's head");
        b[at..at + 2].copy_from_slice(&1199u16.to_le_bytes());
        reseal(b, seed);
    });
    let number = fx.number();
    let before = table_files(&fx.fs);
    let db = open(&fx.fs, fx.opts.clone()).unwrap_or_else(|e| panic!("{what}: open: {e}"));
    let r = db.compact_all();
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "{what}: compact_all over the planted input must be Corruption, got {r:?}"
    );
    assert!(
        db.bad_tables().iter().any(|b| b.number == number),
        "{what}: the table is isolated: {:?}",
        db.bad_tables()
    );
    drop(db);
    assert_eq!(
        table_files(&fx.fs),
        before,
        "{what}: the failed compaction left no output"
    );
}

/// The metadata charge of a `DbIter` over `fx`, every page cached (a
/// full scan first), after a `seek` to `key`.
fn charge_after_seek(fx: &Fx, key: &[u8]) -> u64 {
    let (db, _log) = fx.open(|_| {});
    scan_fwd(&db, None).unwrap_or_else(|e| panic!("{}: warm scan: {e}", fx.name));
    let before = db.memory_usage().metadata.live;
    let mut it = db
        .iter(IterOptions::default())
        .unwrap_or_else(|e| panic!("{}: iter: {e}", fx.name));
    it.seek(key)
        .unwrap_or_else(|e| panic!("{}: seek: {e}", fx.name));
    assert_eq!(
        it.value(),
        fx.model.get(key).map(Vec::as_slice),
        "{}: seek {}",
        fx.name,
        show(key)
    );
    let after = db.memory_usage().metadata.live;
    drop(it);
    after.saturating_sub(before)
}

#[test]
fn user_iterator_holds_no_copy_of_a_group() {
    let ilv = fx_uniform(30, false);
    let runs = fx_uniform_with(30, ValueLayout::Runs, false);
    let key = gkey(5, 1);
    assert_eq!(
        ilv.value_pages_of(&key).len(),
        2,
        "fixture: the value crosses two value pages"
    );
    let (c_ilv, c_runs) = (
        charge_after_seek(&ilv, &key),
        charge_after_seek(&runs, &key),
    );
    // §I.4.3: the memo (2 × 32 B), the hole mask (8 B), the seek key (up
    // to 1,024 B) and the carried-page buffer (4 KiB).
    let items = 2 * 32 + 8 + 1024 + 4096;
    assert!(
        c_ilv <= c_runs + items,
        "an ILV user iterator holds {c_ilv} B after the seek, a runs one {c_runs} B: more than \
         §I.4.3's per-iterator items ({items} B) apart (a copy of the group's covered pages?)"
    );
}
