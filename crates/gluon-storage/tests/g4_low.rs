//! Slice 043, Contents 1 and 2: **a run page a scan needed is admitted
//! `Low`, "inserted so that it is the first to go"**; a run page a `get`
//! needed is `Normal`.
//!
//! On a 1 MiB cache (about 242 pages, two shards), one L0 table of
//! 1,500 B values (`C` = 512), with small regions of inline values between
//! the regions below so that a scan of one region reaches no long group of
//! another:
//!
//! 1. **`get`s admit `Normal` run pages:** one `get` per run page of one
//!    group of region `r` (a key whose value lies on that page alone), so
//!    each run page is read once and not hit again;
//! 2. **a scan admits `Low` run pages:** one `Db::scan` over region `s`
//!    (about 100 run pages); the cache now holds about 170 pages, so
//!    nothing has been evicted yet;
//! 3. **eviction:** one `get` per run page of region `t`, enough new
//!    `Normal` pages to force about 50 evictions, fewer than the scan's
//!    `Low` pages;
//! 4. the `get`s of step 1 again: every one must be a hit (no read). The
//!    scan's `Low` pages are the first to go, so the `Normal` pages of
//!    step 1 are not evicted while `Low` pages remain.
//!
//! On `main` every page is CLOCK's alike, inserted with its reference bit
//! clear: the hand starts at the oldest slots, step 1's, and evicts them
//! first; this fails with about 50 of them read again.
//!
//! A guard in the same file: the scan's run pages are admitted (Contents
//! 2: `Low`, not `Bypass`): the same scan again reads nothing.
//!
//! The steps never hit a page of step 1 before step 4 (a hit would set
//! its reference bit, which CLOCK honours already).

mod g3c_util;
mod g3d_util;
mod g4_util;

use g4_util::*;

const CACHE: u64 = 1 << 20;

fn store() -> Store {
    Store::build(
        "low",
        &[
            Region::new("r", 700, all_run),
            Region::new("rz", 300, all_inline),
            Region::new("s", 280, all_run),
            Region::new("sz", 300, all_inline),
            Region::new("t", 1_200, all_run),
        ],
    )
}

/// One key per run page of group `o`: a key whose value lies on that page
/// alone.
fn one_key_per_run_page(s: &Store, o: u32) -> Vec<Vec<u8>> {
    let kp = s.key_page(o);
    let keys = s.keys_of(o);
    (1..=s.run_pages(o) as u32)
        .filter_map(|j| keys.iter().find(|k| s.needed(k) == [kp + j]).cloned())
        .collect()
}

#[test]
fn a_scans_run_pages_go_before_run_pages_a_get_needed() {
    let s = store();
    let ctx = "low";
    let cap = capacity_pages(CACHE);
    let (db, log) = s.open(read_opts(CACHE), ctx);

    // 1. Normal run pages: the longest group of `r` (not its last).
    let r_groups = s.groups_of("r");
    let g = *r_groups[..r_groups.len() - 1]
        .iter()
        .max_by_key(|&&o| s.run_pages(o))
        .expect("test bug: no r group");
    let r_keys = one_key_per_run_page(&s, g);
    assert!(
        r_keys.len() as u64 + 1 >= s.run_pages(g) && r_keys.len() >= 32,
        "{ctx}: test bug: {} keys for {} run pages of group {g}",
        r_keys.len(),
        s.run_pages(g)
    );
    for k in &r_keys {
        get_logged(&db, &log, &s, k, ctx);
    }
    let e1 = db.cache_entries();
    assert_eq!(
        e1,
        1 + r_keys.len() as u64,
        "{ctx}: test bug: step 1 cached {e1} pages"
    );

    // 2. Low run pages: one scan of `s`.
    let s_first = s.keys.iter().position(|k| k.starts_with(b"s")).unwrap();
    g3c_util::check_scan(
        &db,
        &s.model,
        &s.keys[s_first],
        Some(b"sz"),
        usize::MAX,
        ctx,
    );
    let e2 = db.cache_entries();
    let scanned = e2 - e1;
    assert!(
        scanned >= 80 && e2 <= cap * 3 / 4,
        "{ctx}: test bug: the scan cached {scanned} pages, {e2} in all, of {cap}"
    );
    // The guard: the scan's pages are admitted (the same scan reads nothing).
    log.take();
    g3c_util::check_scan(
        &db,
        &s.model,
        &s.keys[s_first],
        Some(b"sz"),
        usize::MAX,
        ctx,
    );
    let again = table_reads(&log, &s.file);
    assert!(
        again.is_empty(),
        "{ctx}: the scan's pages were not admitted: the same scan again read {again:?}"
    );

    // 3. Normal run pages that force about 50 evictions.
    let t_groups = s.groups_of("t");
    let mut stream = Vec::new();
    for &o in &t_groups {
        stream.extend(one_key_per_run_page(&s, o));
    }
    let need = (cap - e2 + 50) as usize;
    assert!(
        stream.len() >= need,
        "{ctx}: test bug: {} stream pages, want {need}",
        stream.len()
    );
    for k in &stream[..need] {
        get_logged(&db, &log, &s, k, ctx);
    }
    assert_charge(&db, CACHE, ctx);
    assert!(
        (scanned as usize) >= 50 + 20,
        "{ctx}: test bug: {scanned} Low pages for about 50 evictions"
    );

    // 4. The Normal pages of step 1.
    let mut lost = 0;
    for k in &r_keys {
        if !get_logged(&db, &log, &s, k, ctx).is_empty() {
            lost += 1;
        }
    }
    assert_eq!(
        lost,
        0,
        "{ctx}: {lost} of {} run pages a get needed (Normal) were read again (evicted; each \
         re-read may evict the next) while the {scanned} pages of a scan (Low, first to go) \
         were resident; {need} pages were read after the scan into a cache of {cap} pages \
         holding {e2}",
        r_keys.len()
    );
}
