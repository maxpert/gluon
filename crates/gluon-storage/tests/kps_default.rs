//! Slice 061: **the default of `Options::key_page_share` is 50** (slice 043
//! shipped 100). No algorithm changes; only the default does.
//!
//! - **The default** (acceptance 1): `Options::default().key_page_share`
//!   is 50.
//! - **The default reaches the cache** (acceptance 2): a store opened with
//!   the default options, whose key pages with runs (the `Protected`
//!   class) are more than the cache holds, keeps at most half its capacity
//!   protected after they are all read. At 100 they hold it all.
//! - **No starvation at the default** (acceptance 3, POC I7 / I6d): in
//!   that cache, a working set of run pages of a quarter of the cache, each
//!   page re-hit by the `get`s after the one that read it (1,500 B values:
//!   about 2.7 `get`s per run page), is read twice; the second pass reads
//!   at most a tenth of its run pages again. At 100 the protected key pages
//!   fill each shard, so every `Normal` insert is bypassed (cache.rs,
//!   "Bypass") and the second pass rereads every run page: the 8 MiB
//!   ycsb-c cell of I6d/I7 (reads/op 0.83 at 100, 0.54 at 50). A guard at
//!   an explicit share of 50 runs the same workload and passes today.
//! - **Scan survival at the default** (acceptance 4, a guard: passes today
//!   at 100 and, per POC I7 step 1, at every share 0..=100 for scans that
//!   do not overflow the protected class): the setup of `g4_scan_hot.rs`
//!   (2 MiB cache, 32 hot key pages of groups with runs) at the default
//!   options; every hot key page survives a scan of 10x the cache, one
//!   `Db::scan` or scans of 100, inline and run-valued hot keys.
//! - **A pressured scan at the default** (review round 1, a margin guard):
//!   a scan of about 600 key pages with runs (2.5x the protected cap at
//!   50) keeps every hot key page. Before slice 062 survival of such
//!   scans depended on the share (measured cliff: 844 key pages at 50,
//!   1,266 at 100); since 062 a scan's key pages are `Normal` and the
//!   longer scans are `scan_key_normal.rs`'s. See the test.
//!
//! Deterministic: one fixture per test, no randomness, no clock.

mod g3c_util;
mod g3d_util;
mod g4_util;

use std::collections::BTreeSet;

use gluon_storage::{Db, Options};

use g3c_util::show;
use g3d_util::LogFs;
use g4_util::*;

// ---------------------------------------------------------------------------
// Acceptance 1: the default

#[test]
fn key_page_share_defaults_to_50() {
    assert_eq!(
        Options::default().key_page_share,
        50,
        "slice 061: the default key_page_share is 50 (it was 100 before the slice)"
    );
}

// ---------------------------------------------------------------------------
// Acceptances 2 and 3: a cache whose key pages with runs overfill it

/// The starvation cache: 1 MiB (242 pages of `PAGE_COST`).
const STARVE_CACHE: u64 = 1 << 20;

/// A store whose `k` region has key pages with runs (groups of
/// [`quarter_runs`]: a key page and about two run pages) of well over the
/// cache, and a `t` region of 1,500 B run values (a long run per group).
fn starve_store() -> Store {
    let s = Store::build(
        "kps-starve",
        &[
            Region::new("k", 16_000, quarter_runs),
            Region::new("t", 1_200, all_run),
        ],
    );
    let cap = capacity_pages(STARVE_CACHE);
    let with_runs = s
        .groups_of("k")
        .into_iter()
        .filter(|&o| s.run_pages(o) > 0)
        .count() as u64;
    assert!(
        with_runs >= cap * 5 / 4,
        "test bug: {with_runs} k groups with runs, want at least {} (1.25x the cache's \
         {cap} pages)",
        cap * 5 / 4
    );
    s
}

/// One inline key of every `k` group with a run: a `get` of each reads its
/// key page (a `Protected` insert) and nothing else.
fn key_page_keys(s: &Store) -> Vec<Vec<u8>> {
    let groups: Vec<u32> = s
        .groups_of("k")
        .into_iter()
        .filter(|&o| s.run_pages(o) > 0)
        .collect();
    let keys = inline_key_per_group(s, &groups, usize::MAX);
    assert!(
        keys.len() as u64 >= capacity_pages(STARVE_CACHE) * 5 / 4,
        "test bug: only {} inline keys of k groups with runs",
        keys.len()
    );
    keys
}

/// Reads every key page of `keys`, twice (as `g4_share.rs` loads them).
fn load_key_pages(db: &Db, log: &LogFs, s: &Store, keys: &[Vec<u8>], ctx: &str) {
    for _ in 0..2 {
        for k in keys {
            get_logged(db, log, s, k, ctx);
        }
    }
    assert_charge(db, STARVE_CACHE, &format!("{ctx}: after the key pages"));
}

/// The working set: the first keys of the `t` region, in order, until
/// their run pages reach a quarter of the cache; and those pages.
fn working_set(s: &Store) -> (Vec<Vec<u8>>, BTreeSet<u32>) {
    let want = capacity_pages(STARVE_CACHE) / 4;
    let mut keys = Vec::new();
    let mut pages = BTreeSet::new();
    'groups: for o in s.groups_of("t") {
        for k in s.keys_of(o) {
            if pages.len() as u64 >= want {
                break 'groups;
            }
            let needed = s.needed(&k);
            if needed.is_empty() {
                continue;
            }
            pages.extend(needed);
            keys.push(k);
        }
    }
    assert!(
        pages.len() as u64 >= want,
        "test bug: the t region has {} run pages, want {want}",
        pages.len()
    );
    // Each run page is read by more than one get of the set (re-hit).
    assert!(
        keys.len() >= pages.len() * 2,
        "test bug: {} gets over {} run pages: the pages are not re-hit",
        keys.len(),
        pages.len()
    );
    (keys, pages)
}

/// One pass of `get`s over `keys`: the run-page reads it made (a needed
/// run page covered by a table read of its `get`).
fn run_page_reads(db: &Db, log: &LogFs, s: &Store, keys: &[Vec<u8>], ctx: &str) -> u64 {
    let mut n = 0u64;
    for k in keys {
        let needed = s.needed(k);
        let reads = get_logged(db, log, s, k, ctx);
        n += needed
            .iter()
            .filter(|&&p| reads.iter().any(|r| covers(r, p)))
            .count() as u64;
    }
    n
}

/// What [`starve`] measured (every field is printed by the failure
/// messages through `Debug`).
#[derive(Debug)]
#[allow(dead_code)]
struct Starve {
    /// Distinct run pages of the working set.
    ws_pages: u64,
    /// Gets per pass.
    ws_gets: u64,
    /// Run-page reads of the first and second pass.
    first: u64,
    second: u64,
    /// The protected charge after the key pages were read, and at the end.
    protected_loaded: u64,
    protected_end: u64,
    /// Entries at the end.
    entries: u64,
}

/// The starvation workload at `opts`: every key page with runs of `k`
/// read twice (more than the cache holds), then the working set twice.
fn starve(opts: Options, ctx: &str) -> Starve {
    let s = starve_store();
    let keys = key_page_keys(&s);
    let (ws, ws_pages) = working_set(&s);
    let (db, log) = s.open(opts, ctx);
    load_key_pages(&db, &log, &s, &keys, ctx);
    let protected_loaded = db.cache_protected_usage();
    let first = run_page_reads(&db, &log, &s, &ws, ctx);
    assert_charge(&db, STARVE_CACHE, &format!("{ctx}: after the first pass"));
    assert!(
        first >= ws_pages.len() as u64,
        "{ctx}: test bug: the first pass read {first} run pages of {}",
        ws_pages.len()
    );
    let second = run_page_reads(&db, &log, &s, &ws, ctx);
    assert_charge(&db, STARVE_CACHE, &format!("{ctx}: after the second pass"));
    let r = Starve {
        ws_pages: ws_pages.len() as u64,
        ws_gets: ws.len() as u64,
        first,
        second,
        protected_loaded,
        protected_end: db.cache_protected_usage(),
        entries: db.cache_entries(),
    };
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    println!("{ctx}: {r:?}");
    r
}

fn assert_not_starved(r: &Starve, ctx: &str) {
    assert!(
        r.second * 10 <= r.ws_pages,
        "{ctx}: {r:?}: the second pass over a working set of {} run pages (a quarter of the \
         {}-page cache, each page re-hit) read {} run pages again (the first {}), want at most \
         a tenth: the run pages were not admitted beside the protected key pages \
         ({} B protected of {STARVE_CACHE} B)",
        r.ws_pages,
        capacity_pages(STARVE_CACHE),
        r.second,
        r.first,
        r.protected_loaded
    );
}

/// Acceptance 2: with the default options the protected key pages hold at
/// most half the cache, however many are read.
#[test]
fn default_share_keeps_protected_key_pages_within_half_the_cache() {
    let ctx = "default options, key pages with runs of 1.25x+ the cache";
    let s = starve_store();
    let keys = key_page_keys(&s);
    let (db, log) = s.open(read_opts(STARVE_CACHE), ctx);
    load_key_pages(&db, &log, &s, &keys, ctx);
    let protected = db.cache_protected_usage();
    assert!(
        protected > 0,
        "{ctx}: test bug: nothing protected after reading {} key pages with runs",
        keys.len()
    );
    assert!(
        protected <= STARVE_CACHE * 50 / 100,
        "{ctx}: {protected} B protected of {STARVE_CACHE} B ({:.0}%) after reading {} key \
         pages with runs ({} entries): the default share is 50%",
        protected as f64 * 100.0 / STARVE_CACHE as f64,
        keys.len(),
        db.cache_entries()
    );
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

/// Acceptance 3: with the default options, re-hit run pages are admitted
/// in a cache whose key pages with runs overfill it.
#[test]
fn default_share_admits_re_hit_run_pages_beside_overfull_key_pages() {
    let ctx = "default options, starvation workload";
    let r = starve(read_opts(STARVE_CACHE), ctx);
    assert_not_starved(&r, ctx);
}

/// Guard for acceptance 3 (passes before the slice): the same workload at
/// an explicit share of 50 is not starved, so a red
/// `default_share_admits_...` means the default, not the workload.
#[test]
fn explicit_share_50_admits_re_hit_run_pages_beside_overfull_key_pages() {
    let ctx = "share 50, starvation workload";
    let mut o = read_opts(STARVE_CACHE);
    o.key_page_share = 50;
    let r = starve(o, ctx);
    assert!(
        r.protected_loaded <= STARVE_CACHE * 50 / 100,
        "{ctx}: {r:?}: past the share"
    );
    assert_not_starved(&r, ctx);
}

// ---------------------------------------------------------------------------
// Acceptance 4 (guard): hot key pages through a scan, at the default

/// The scan cache: 2 MiB, as `g4_scan_hot.rs`.
const SCAN_CACHE: u64 = 2 << 20;
const HOT_GROUPS: usize = 32;

/// `g4_scan_hot.rs`'s store: `h` groups each with a run (1,500 B and
/// 100 B values alternating), and an `s` region of 1,500 B values of at
/// least 10x the cache.
fn scan_store() -> Store {
    let s_keys = (10 * SCAN_CACHE as usize / RUN_LEN) * 21 / 20;
    let s = Store::build(
        "kps-scan-hot",
        &[
            Region::new("h", 2_000, alternating),
            Region::new("s", s_keys, all_run),
        ],
    );
    let scan_bytes = s.region_bytes("s");
    assert!(
        scan_bytes >= 10 * SCAN_CACHE,
        "test bug: the scanned region is {scan_bytes} B, under 10x the cache"
    );
    s
}

/// One key per `h` group (each with a run), inline or run-valued, with its
/// group's key page.
fn hot_keys(s: &Store, inline: bool) -> Vec<(Vec<u8>, u32)> {
    let mut out = Vec::new();
    for o in s.groups_of("h") {
        if out.len() == HOT_GROUPS {
            break;
        }
        assert!(s.run_pages(o) > 0, "test bug: hot group {o} has no run");
        if let Some(k) = s
            .keys_of(o)
            .into_iter()
            .find(|k| s.model.contains_key(k) && s.inline(k) == inline)
        {
            out.push((k, s.key_page(o)));
        }
    }
    assert!(out.len() >= 24, "test bug: only {} hot groups", out.len());
    out
}

/// Gets of the hot set that did not read their key page.
fn hits(db: &Db, log: &LogFs, s: &Store, hot: &[(Vec<u8>, u32)], ctx: &str) -> u64 {
    let mut n = 0;
    for (k, kp) in hot {
        let reads = get_logged(db, log, s, k, ctx);
        if !reads.iter().any(|r| covers(r, *kp)) {
            n += 1;
        }
    }
    n
}

#[derive(Clone, Copy, Debug)]
enum Scan {
    /// One `Db::scan` of the whole region.
    Whole,
    /// Scans of 100 entries, each from the key after the last.
    Short,
}

fn hot_set_through_a_scan_at_the_default(inline: bool, scan: Scan) {
    let s = scan_store();
    let ctx = format!(
        "default options, scan-hot ({} hot keys, {scan:?} scan, cache {SCAN_CACHE} B)",
        if inline { "inline" } else { "run-valued" }
    );
    let (db, log) = s.open(read_opts(SCAN_CACHE), &ctx);
    let hot = hot_keys(&s, inline);
    for _ in 0..2 {
        for (k, _) in &hot {
            get_logged(&db, &log, &s, k, &ctx);
        }
    }
    let before = hits(&db, &log, &s, &hot, &ctx);
    assert_eq!(
        before,
        hot.len() as u64,
        "{ctx}: test bug: the hot set does not fit the cache before the scan"
    );
    assert_charge(&db, SCAN_CACHE, &format!("{ctx}: before the scan"));

    let s_keys = s.regions[1].n;
    match scan {
        Scan::Whole => {
            g3c_util::check_scan(&db, &s.model, b"s", None, usize::MAX, &ctx);
        }
        Scan::Short => {
            let mut start = b"s".to_vec();
            let mut seen = 0usize;
            loop {
                let got = db
                    .scan(&start, None, 100)
                    .unwrap_or_else(|e| panic!("{ctx}: scan from {}: {e}", show(&start)));
                let want = g3c_util::model_scan(&s.model, &start, None, 100);
                assert!(
                    got == want,
                    "{ctx}: scan from {}: not the model's",
                    show(&start)
                );
                seen += got.len();
                match got.last() {
                    Some((k, _)) if got.len() == 100 => {
                        start = k.clone();
                        start.push(0);
                    }
                    _ => break,
                }
            }
            assert_eq!(seen, s_keys, "{ctx}: the short scans covered the region");
        }
    }
    log.take();
    assert_charge(&db, SCAN_CACHE, &format!("{ctx}: after the scan"));

    let after = hits(&db, &log, &s, &hot, &ctx);
    assert_eq!(
        after, before,
        "{ctx}: {after} of {before} hot key pages survived a scan of 10x the cache at the \
         default share (POC I7 step 1: all survive at every share 0..=100)"
    );
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

#[test]
fn inline_hot_key_pages_survive_a_whole_scan_at_the_default_share() {
    hot_set_through_a_scan_at_the_default(true, Scan::Whole);
}

#[test]
fn inline_hot_key_pages_survive_short_scans_at_the_default_share() {
    hot_set_through_a_scan_at_the_default(true, Scan::Short);
}

#[test]
fn run_valued_hot_key_pages_survive_a_whole_scan_at_the_default_share() {
    hot_set_through_a_scan_at_the_default(false, Scan::Whole);
}

// ---------------------------------------------------------------------------
// Review round 1 (a margin guard): hot key pages through a scan that
// pressures the protected class, at the default

/// Key pages with runs the pressured scan reads: about 2.5x the protected
/// cap of [`SCAN_CACHE`] at the default share (485 pages, about 240
/// protected at 50).
const PRESSURED_WITH_RUNS: std::ops::RangeInclusive<u64> = 580..=630;

/// A store of `g4_scan_hot.rs`'s `h` region and a scanned region of 23,000
/// keys of [`quarter_runs`] (`s`: 700 B run values every fourth key, so
/// many key pages with runs) then 12,000 keys of 1,500 B values (`t`: long runs, the bulk of
/// the bytes). The scan reads about 607 key pages with runs (538 + 69)
/// and about 11.9x the cache.
fn pressured_scan_store() -> Store {
    Store::build(
        "kps-pressured-scan",
        &[
            Region::new("h", 2_000, alternating),
            Region::new("s", 23_000, quarter_runs),
            Region::new("t", 12_000, all_run),
        ],
    )
}

/// **A margin guard, not a proof of share independence.** At the default
/// share, the 32 inline hot key pages of [`hot_keys`], warmed as
/// [`hot_set_through_a_scan_at_the_default`] does, all survive one
/// `Db::scan` of the `s` and `t` regions: about 600 key pages with runs
/// (2.5x the protected cap of about 240 pages), over 10x the cache.
///
/// Until slice 062, scan-read key pages with runs were `Protected`
/// inserts, so a scan of enough of them overflowed the protected class and
/// the hot key pages went. Measured in review round 1 (2 MiB cache, these
/// hot keys): all 32 survived up to 844 scanned key pages with runs at 50
/// (loss began by 867), and up to 1,266 at 100; past that, both lost every
/// hot page. This guard sits about 30% below that cliff at 50, so it
/// passes before and after slice 062, which admits a scan's key pages
/// `Normal` (`scan_key_normal.rs` holds the longer scans).
///
/// It caught a `victim()` that ignores frequency for the `Main` and
/// `Protected` classes (0 of 32 kept at 703 pages, 9 of 32 at 469) only
/// while scans admitted key pages `Protected`, before slice 062; since
/// 062 it no longer does (measured in 062's review round 1). The `Main`
/// half of that mutation is caught by `s3fifo_policy.rs`'s
/// `main_reinserts_an_entry_with_frequency_minus_1` and by
/// `s3fifo_replay.rs`; the `Protected` half by `protected_freq.rs`. It
/// asserts nothing on run pages, which a scan may evict by design, so a
/// mutation that only drops the hot run pages goes uncaught.
#[test]
fn hot_key_pages_survive_a_scan_of_2_5x_the_protected_cap_at_the_default() {
    let ctx = "default options, pressured scan (about 600 key pages with runs)";
    let s = pressured_scan_store();
    let scanned: Vec<u32> = s
        .groups_of("s")
        .into_iter()
        .chain(s.groups_of("t"))
        .collect();
    let with_runs = scanned.iter().filter(|&&o| s.run_pages(o) > 0).count() as u64;
    assert!(
        PRESSURED_WITH_RUNS.contains(&with_runs),
        "{ctx}: test bug: the scan reads {with_runs} key pages with runs, want \
         {PRESSURED_WITH_RUNS:?}"
    );
    let cap = capacity_pages(SCAN_CACHE) * 50 / 100;
    assert!(
        with_runs * 10 >= cap * 24,
        "{ctx}: test bug: {with_runs} key pages with runs, under 2.4x the protected cap {cap}"
    );
    let bytes = s.region_bytes("s") + s.region_bytes("t");
    assert!(
        bytes >= 10 * SCAN_CACHE,
        "{ctx}: test bug: the scanned region is {bytes} B, under 10x the cache"
    );

    let (db, log) = s.open(read_opts(SCAN_CACHE), ctx);
    let hot = hot_keys(&s, true);
    assert_eq!(
        hot.len(),
        HOT_GROUPS,
        "{ctx}: test bug: {} hot keys",
        hot.len()
    );
    for _ in 0..2 {
        for (k, _) in &hot {
            get_logged(&db, &log, &s, k, ctx);
        }
    }
    let before = hits(&db, &log, &s, &hot, ctx);
    assert_eq!(
        before,
        hot.len() as u64,
        "{ctx}: test bug: the hot set does not fit the cache before the scan"
    );
    assert_charge(&db, SCAN_CACHE, &format!("{ctx}: before the scan"));

    g3c_util::check_scan(&db, &s.model, b"s", None, usize::MAX, ctx);
    log.take();
    assert_charge(&db, SCAN_CACHE, &format!("{ctx}: after the scan"));

    let after = hits(&db, &log, &s, &hot, ctx);
    assert_eq!(
        after,
        before,
        "{ctx}: {after} of {before} hot key pages survived a scan of {with_runs} key pages \
         with runs ({:.1}x the cache); measured: all survive up to 844 at 50",
        bytes as f64 / SCAN_CACHE as f64
    );
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}
