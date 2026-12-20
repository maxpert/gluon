//! Slice 062: **key pages a scan reads are admitted `Normal`, not
//! `Protected`** (POC I8). Point-get admission is unchanged (a key page
//! with runs is `Protected`), a scan's run pages stay `Low`, a key page
//! with no run stays `Normal`, and a hit promotes nothing.
//!
//! - **Hot key pages survive long scans** (acceptance 1): the setup of
//!   `kps_default.rs`'s pressured scan (2 MiB cache of 485 pages, 32 inline
//!   hot key pages of groups with runs, warmed by two passes of `get`s)
//!   keeps all 32 through one scan of about 1,440 key pages with runs (6x
//!   the protected cap at the default share of 50, about 3x the cache's
//!   pages; 15x the cache in bytes) at the default share and at an
//!   explicit 100, and through about 2,190 at the default. Today a scan admits those key pages `Protected`, they
//!   overflow the protected class, and the hot pages go: 0 of 32 (POC I8,
//!   from about 938 key pages at 50 and 1,406 at 100). Also through short
//!   scans (100 entries each) and a reverse iteration of the same region.
//! - **Scan-warmed hot key pages survive** (acceptance 2): the hot region
//!   is first read by a scan (the bench's `--warmup-scan` shape), then by
//!   the `get`s, then the long scan runs. A hot page a scan loaded first
//!   keeps the class the scan gave it (a hit promotes nothing), so a scan
//!   class that the next scan evicts first (`Low`) loses every hot page
//!   (POC I8 variant L: 0 of 32 even at 572 key pages). The short-scan
//!   case passes today and fails under `Low`: it guards against that
//!   variant.
//! - **A get-admitted key page stays `Protected` through a scan of its
//!   group** (acceptance 3, a guard): a scan that hits the page, or that
//!   refills its group because its run pages are not cached (the insert of
//!   a key the cache holds keeps its entry), leaves it on the protected
//!   list and the protected charge unchanged.
//! - **A scan protects no key page** (acceptance 4): a fresh cache warmed
//!   only by a scan of key pages with runs holds no protected bytes; each
//!   such key page is inserted `Normal` and held on S3-FIFO's queues.
//! - **Unchanged admission** (acceptance 5, guards): a scan's run pages
//!   are `Low` and its key pages with no run `Normal`; a point `get`'s key
//!   page with runs is `Protected`.
//!
//! The class of an insert and of an entry is read through the cache's
//! diagnostics (`Db::page_cache`: `trace_start`/`trace_take`,
//! `s3fifo_place`, `Db::cache_protected_usage`), the hot set's survival
//! through the table reads a `get` makes (`g3d_util::LogFs`).
//!
//! Deterministic: one fixture per test, no randomness, no clock, no sleep.

mod g3c_util;
mod g3d_util;
mod g4_util;

use std::collections::BTreeMap;

use gluon_storage::cache::{InsertOutcome, Priority, TraceEvent, TraceKind};
use gluon_storage::{Db, IterOptions, Options};

use g3c_util::show;
use g3d_util::LogFs;
use g4_util::*;

/// The cache of every survival test: 2 MiB (485 pages of `PAGE_COST`), as
/// `g4_scan_hot.rs` and `kps_default.rs`.
const SCAN_CACHE: u64 = 2 << 20;

/// Hot key pages (one inline key per hot group).
const HOT_GROUPS: usize = 32;

/// The cache key word of key page `page` (`page << 2 | 0`, `cache.rs`).
fn key_index(page: u32) -> u64 {
    u64::from(page) << 2
}

/// The cache key word of run page `page` (`page << 2 | 1`).
fn run_index(page: u32) -> u64 {
    u64::from(page) << 2 | 1
}

/// The cache's object id of the store's table (the first key word).
fn object_id(s: &Store) -> u64 {
    s.live.table.footer().object_id
}

/// Options at `share` (`None`: the default).
fn opts(share: Option<u8>) -> Options {
    let mut o = read_opts(SCAN_CACHE);
    if let Some(p) = share {
        o.key_page_share = p;
    }
    o
}

// ---------------------------------------------------------------------------
// The pressured-scan fixture (POC I8's `pressured_scan`)

/// A scan length: `q` keys of [`quarter_runs`] (`s`: nearly every group a
/// key page with runs) then `r` keys of 1,500 B values (`t`: long runs),
/// and the range of key pages with runs the scan must read.
#[derive(Clone, Copy, Debug)]
struct Len {
    q: usize,
    r: usize,
    with_runs: (u64, u64),
}

/// About 572 scanned key pages with runs (POC I8's shortest; 2.4x the
/// protected cap at 50).
const KP_572: Len = Len {
    q: 22_000,
    r: 10_000,
    with_runs: (540, 610),
};

/// About 1,440 (POC I8: 0 of 32 kept today at 50 and at 100).
const KP_1440: Len = Len {
    q: 59_000,
    r: 10_000,
    with_runs: (1_400, 1_490),
};

/// About 2,190 (POC I8's longest).
const KP_2190: Len = Len {
    q: 91_000,
    r: 10_000,
    with_runs: (2_120, 2_260),
};

/// How the hot set is warmed before the pressured scan.
#[derive(Clone, Copy, Debug)]
enum Warm {
    /// Two passes of `get`s of the hot keys.
    Gets,
    /// One `Db::scan` of the whole `h` region, then two passes of `get`s.
    ScanThenGets,
}

/// How the pressured region is scanned.
#[derive(Clone, Copy, Debug)]
enum Scan {
    /// One `Db::scan` from `s` to the end.
    Whole,
    /// `Db::scan`s of 100 entries, each from the key after the last.
    Short,
    /// One `DbIter` from the last key back to `s`.
    Reverse,
}

/// What [`pressured`] measured.
#[derive(Debug)]
#[allow(dead_code)]
struct Outcome {
    /// Hot gets that hit their key page before and after the scan.
    before: u64,
    after: u64,
    /// Scanned key pages with runs.
    with_runs: u64,
    /// The scanned bytes over the cache.
    times_cache: f64,
    /// The protected charge before and after the pressured scan.
    protected_before: u64,
    protected_after: u64,
}

fn pressured_store(len: Len) -> Store {
    Store::build(
        "scan-key-normal-pressured",
        &[
            Region::new("h", 2_000, alternating),
            Region::new("s", len.q, quarter_runs),
            Region::new("t", len.r, all_run),
        ],
    )
}

/// One key per `h` group (each with a run), inline, with its group's key
/// page: the first [`HOT_GROUPS`] groups of `h`.
fn hot_keys(s: &Store, ctx: &str) -> Vec<(Vec<u8>, u32)> {
    let mut out = Vec::new();
    for o in s.groups_of("h") {
        if out.len() == HOT_GROUPS {
            break;
        }
        assert!(
            s.run_pages(o) > 0,
            "{ctx}: test bug: hot group {o} has no run"
        );
        if let Some(k) = s
            .keys_of(o)
            .into_iter()
            .find(|k| s.model.contains_key(k) && s.inline(k))
        {
            out.push((k, s.key_page(o)));
        }
    }
    assert_eq!(
        out.len(),
        HOT_GROUPS,
        "{ctx}: test bug: {} hot groups with an inline key",
        out.len()
    );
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

fn short_scans(db: &Db, s: &Store, from: &[u8], ctx: &str) -> usize {
    let mut start = from.to_vec();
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
            _ => return seen,
        }
    }
}

fn reverse_scan(db: &Db, s: &Store, lower: &[u8], ctx: &str) -> usize {
    let mut it = db
        .iter(IterOptions::default().lower_bound(lower))
        .unwrap_or_else(|e| panic!("{ctx}: iter: {e}"));
    it.seek_to_last()
        .unwrap_or_else(|e| panic!("{ctx}: seek_to_last: {e}"));
    let mut want = s
        .model
        .range::<[u8], _>((std::ops::Bound::Included(lower), std::ops::Bound::Unbounded))
        .rev();
    let mut seen = 0usize;
    while it.valid() {
        let (k, v) = (it.key().expect("valid"), it.value().expect("valid"));
        let (wk, wv) = want
            .next()
            .unwrap_or_else(|| panic!("{ctx}: reverse: {} past the model's first", show(k)));
        assert!(
            k == wk.as_slice() && v == wv.as_slice(),
            "{ctx}: reverse: got {} ({} B), want {} ({} B)",
            show(k),
            v.len(),
            show(wk),
            wv.len()
        );
        seen += 1;
        it.prev().unwrap_or_else(|e| panic!("{ctx}: prev: {e}"));
    }
    assert!(want.next().is_none(), "{ctx}: reverse: stopped early");
    seen
}

/// The 32 inline hot key pages warmed by `warm`, then the `s` and `t`
/// regions scanned by `scan`, at `share`.
fn pressured(share: Option<u8>, len: Len, warm: Warm, scan: Scan) -> Outcome {
    let o = opts(share);
    let ctx = format!(
        "share {} ({}), {len:?}, warm {warm:?}, scan {scan:?}, cache {SCAN_CACHE} B",
        o.key_page_share,
        if share.is_none() {
            "default"
        } else {
            "explicit"
        }
    );
    let ctx = ctx.as_str();
    let s = pressured_store(len);
    let scanned: Vec<u32> = s
        .groups_of("s")
        .into_iter()
        .chain(s.groups_of("t"))
        .collect();
    let with_runs = scanned.iter().filter(|&&g| s.run_pages(g) > 0).count() as u64;
    assert!(
        (len.with_runs.0..=len.with_runs.1).contains(&with_runs),
        "{ctx}: test bug: the scan reads {with_runs} key pages with runs, want {:?}",
        len.with_runs
    );
    let bytes = s.region_bytes("s") + s.region_bytes("t");
    assert!(
        bytes >= 10 * SCAN_CACHE,
        "{ctx}: test bug: the scanned region is {bytes} B, under 10x the cache"
    );

    let (db, log) = s.open(o, ctx);
    let hot = hot_keys(&s, ctx);
    if let Warm::ScanThenGets = warm {
        g3c_util::check_scan(&db, &s.model, b"h", Some(b"s"), usize::MAX, ctx);
        log.take();
    }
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
    let protected_before = db.cache_protected_usage();

    let n = s.regions[1].n + s.regions[2].n;
    match scan {
        Scan::Whole => g3c_util::check_scan(&db, &s.model, b"s", None, usize::MAX, ctx),
        Scan::Short => assert_eq!(short_scans(&db, &s, b"s", ctx), n, "{ctx}: short scans"),
        Scan::Reverse => assert_eq!(reverse_scan(&db, &s, b"s", ctx), n, "{ctx}: reverse"),
    }
    log.take();
    assert_charge(&db, SCAN_CACHE, &format!("{ctx}: after the scan"));
    let protected_after = db.cache_protected_usage();

    let after = hits(&db, &log, &s, &hot, ctx);
    let r = Outcome {
        before,
        after,
        with_runs,
        times_cache: bytes as f64 / SCAN_CACHE as f64,
        protected_before,
        protected_after,
    };
    println!("{ctx}: {r:?}");
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    assert_eq!(
        r.after, r.before,
        "{ctx}: {r:?}: {} of {} hot key pages survived a scan of {} key pages with runs \
         ({:.1}x the cache). Slice 062: a scan admits its key pages Normal, so they never \
         fill the protected class (POC I8: all 32 survive up to 2,190 at 50 and 100)",
        r.after, r.before, r.with_runs, r.times_cache
    );
    r
}

// ---------------------------------------------------------------------------
// Acceptance 1: hot key pages warmed by gets survive a long scan

#[test]
fn hot_key_pages_survive_a_scan_of_1440_key_pages_with_runs_at_the_default_share() {
    pressured(None, KP_1440, Warm::Gets, Scan::Whole);
}

#[test]
fn hot_key_pages_survive_a_scan_of_1440_key_pages_with_runs_at_share_100() {
    pressured(Some(100), KP_1440, Warm::Gets, Scan::Whole);
}

#[test]
fn hot_key_pages_survive_a_scan_of_2190_key_pages_with_runs_at_the_default_share() {
    pressured(None, KP_2190, Warm::Gets, Scan::Whole);
}

#[test]
fn hot_key_pages_survive_short_scans_of_1440_key_pages_with_runs_at_the_default_share() {
    pressured(None, KP_1440, Warm::Gets, Scan::Short);
}

#[test]
fn hot_key_pages_survive_a_reverse_scan_of_1440_key_pages_with_runs_at_the_default_share() {
    pressured(None, KP_1440, Warm::Gets, Scan::Reverse);
}

// ---------------------------------------------------------------------------
// Acceptance 2: hot key pages first loaded by a scan

/// Red today (POC I8: 0 of 32 at 1,440 with a scan warm-up at 50).
#[test]
fn scan_warmed_hot_key_pages_survive_a_scan_of_1440_key_pages_with_runs_at_the_default_share() {
    pressured(None, KP_1440, Warm::ScanThenGets, Scan::Whole);
}

/// Red today (POC I8: 0 of 32 at 2,190 with a scan warm-up at 100).
#[test]
fn scan_warmed_hot_key_pages_survive_a_scan_of_2190_key_pages_with_runs_at_share_100() {
    pressured(Some(100), KP_2190, Warm::ScanThenGets, Scan::Whole);
}

/// A guard against a scan class the next scan evicts first (`Low`): green
/// today (32 of 32 kept, the scan-read key pages `Protected`), red under
/// POC I8's variant L (0 of 32).
#[test]
fn scan_warmed_hot_key_pages_survive_a_scan_of_572_key_pages_with_runs_at_the_default_share() {
    pressured(None, KP_572, Warm::ScanThenGets, Scan::Whole);
}

// ---------------------------------------------------------------------------
// The class of single pages (a small store that fits the cache)

/// A store whose `a` groups each have a run (every fourth value 700 B) and
/// whose `d` groups have none (every value inline), all of it well within
/// [`SCAN_CACHE`]: nothing is evicted.
fn class_store(ctx: &str) -> Store {
    let s = Store::build(
        "scan-key-normal-class",
        &[
            Region::new("a", 1_000, quarter_runs),
            Region::new("d", 1_000, all_inline),
        ],
    );
    let bytes = s.region_bytes("a") + s.region_bytes("d");
    assert!(
        bytes * 2 <= SCAN_CACHE,
        "{ctx}: test bug: the store's groups are {bytes} B, over half the cache"
    );
    assert!(
        s.groups_of("a")
            .iter()
            .filter(|&&g| s.run_pages(g) > 0)
            .count()
            >= 8,
        "{ctx}: test bug: too few a groups with runs"
    );
    assert!(
        s.groups_of("d").iter().all(|&g| s.run_pages(g) == 0),
        "{ctx}: test bug: a d group has a run"
    );
    s
}

/// The cache events of `trace` for the store's table, by key word.
fn by_key(trace: &[TraceEvent], id: u64) -> BTreeMap<u64, Vec<TraceKind>> {
    let mut m: BTreeMap<u64, Vec<TraceKind>> = BTreeMap::new();
    for e in trace.iter().filter(|e| e.file == id) {
        m.entry(e.index).or_default().push(e.kind);
    }
    m
}

/// The inserts recorded for `index`.
fn inserts(m: &BTreeMap<u64, Vec<TraceKind>>, index: u64) -> Vec<(Priority, InsertOutcome)> {
    m.get(&index)
        .map(|v| {
            v.iter()
                .filter_map(|k| match k {
                    TraceKind::Insert(p, o) => Some((*p, *o)),
                    _ => None,
                })
                .collect()
        })
        .unwrap_or_default()
}

/// A scan of the whole store into a fresh cache, recorded: the events by
/// key word.
fn traced_scan_of_a_fresh_cache(
    s: &Store,
    share: Option<u8>,
    ctx: &str,
) -> (Db, BTreeMap<u64, Vec<TraceKind>>) {
    let (db, _log) = s.open(opts(share), ctx);
    assert_eq!(
        db.cache_protected_usage(),
        0,
        "{ctx}: test bug: a fresh cache holds protected pages"
    );
    let pages = db.page_cache().expect("a block cache");
    pages.trace_start();
    g3c_util::check_scan(&db, &s.model, b"a", None, usize::MAX, ctx);
    let trace = pages.trace_take();
    assert_charge(&db, SCAN_CACHE, &format!("{ctx}: after the scan"));
    let m = by_key(&trace, object_id(s));
    (db, m)
}

/// Acceptance 4: a fresh cache warmed only by a scan of key pages with
/// runs holds no protected charge, and each such key page was inserted
/// `Normal` and is held on S3-FIFO's queues. Red today: the scan admits
/// them `Protected`.
fn scan_only_warm_up_protects_nothing(share: Option<u8>) {
    let ctx = format!("scan-only warm-up, share {:?}", share);
    let ctx = ctx.as_str();
    let s = class_store(ctx);
    let id = object_id(&s);
    let (db, m) = traced_scan_of_a_fresh_cache(&s, share, ctx);
    let with_runs: Vec<u32> = s
        .groups_of("a")
        .into_iter()
        .filter(|&g| s.run_pages(g) > 0)
        .collect();
    let protected = db.cache_protected_usage();
    let pages = db.page_cache().expect("a block cache");
    let mut wrong = Vec::new();
    for &g in &with_runs {
        let kp = s.key_page(g);
        let ins = inserts(&m, key_index(kp));
        let place = pages.s3fifo_place(id, key_index(kp));
        let ok = ins == [(Priority::Normal, InsertOutcome::Admitted(Priority::Normal))]
            && place.is_some();
        if !ok {
            wrong.push(format!(
                "group {g} key page {kp}: inserts {ins:?}, S3-FIFO place {place:?}"
            ));
        }
    }
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    assert_eq!(
        protected,
        0,
        "{ctx}: {protected} B protected ({} pages) after a scan of {} key pages with runs into \
         a fresh cache: slice 062 admits a scan's key pages Normal",
        protected / PAGE_COST,
        with_runs.len()
    );
    assert!(
        wrong.is_empty(),
        "{ctx}: {} of {} key pages with runs a scan read were not inserted once as \
         Normal (admitted Normal) and held on S3-FIFO's queues; first: {:?}",
        wrong.len(),
        with_runs.len(),
        &wrong[..wrong.len().min(4)]
    );
}

#[test]
fn a_scan_only_warm_up_protects_no_key_page_at_the_default_share() {
    scan_only_warm_up_protects_nothing(None);
}

#[test]
fn a_scan_only_warm_up_protects_no_key_page_at_share_100() {
    scan_only_warm_up_protects_nothing(Some(100));
}

/// Acceptance 5 (a guard, green today): a scan's run pages are inserted
/// `Low` and held so, and its key pages with no run `Normal`.
#[test]
fn a_scan_admits_run_pages_low_and_key_pages_without_runs_normal() {
    let ctx = "scan admission of run pages and of key pages without runs";
    let s = class_store(ctx);
    let id = object_id(&s);
    let (db, m) = traced_scan_of_a_fresh_cache(&s, None, ctx);
    let pages = db.page_cache().expect("a block cache");
    let mut runs = 0;
    for g in s.groups_of("a") {
        for j in 1..=s.run_pages(g) as u32 {
            let p = s.key_page(g) + j;
            let ins = inserts(&m, run_index(p));
            assert_eq!(
                ins,
                [(Priority::Low, InsertOutcome::Admitted(Priority::Low))],
                "{ctx}: run page {p} of group {g}"
            );
            assert_eq!(
                pages.s3fifo_place(id, run_index(p)),
                None,
                "{ctx}: run page {p} of group {g} is on S3-FIFO's queues, not Low's"
            );
            runs += 1;
        }
    }
    assert!(runs > 0, "{ctx}: test bug: no run pages");
    for g in s.groups_of("d") {
        let kp = s.key_page(g);
        assert_eq!(
            inserts(&m, key_index(kp)),
            [(Priority::Normal, InsertOutcome::Admitted(Priority::Normal))],
            "{ctx}: key page {kp} of group {g} (no run)"
        );
        assert!(
            pages.s3fifo_place(id, key_index(kp)).is_some(),
            "{ctx}: key page {kp} of group {g} (no run) is not on S3-FIFO's queues"
        );
    }
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

/// Acceptance 5 (a guard, green today): a `get`'s key page with runs is
/// inserted `Protected` and held so; the slice changes scans only.
#[test]
fn a_get_still_admits_a_key_page_with_runs_protected() {
    let ctx = "get admission of key pages with runs";
    let s = class_store(ctx);
    let id = object_id(&s);
    let (db, log) = s.open(opts(None), ctx);
    let groups: Vec<u32> = s
        .groups_of("a")
        .into_iter()
        .filter(|&g| s.run_pages(g) > 0)
        .collect();
    let keys = inline_key_per_group(&s, &groups, usize::MAX);
    assert_eq!(keys.len(), groups.len(), "{ctx}: test bug: inline keys");
    let pages = db.page_cache().expect("a block cache");
    pages.trace_start();
    for k in &keys {
        get_logged(&db, &log, &s, k, ctx);
    }
    let m = by_key(&pages.trace_take(), id);
    for &g in &groups {
        let kp = s.key_page(g);
        assert_eq!(
            inserts(&m, key_index(kp)),
            [(
                Priority::Protected,
                InsertOutcome::Admitted(Priority::Protected)
            )],
            "{ctx}: key page {kp} of group {g}"
        );
        assert_eq!(
            pages.s3fifo_place(id, key_index(kp)),
            None,
            "{ctx}: key page {kp} of group {g} is on S3-FIFO's queues"
        );
    }
    assert_eq!(
        db.cache_protected_usage(),
        groups.len() as u64 * PAGE_COST,
        "{ctx}: the protected charge is not the {} key pages the gets read",
        groups.len()
    );
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

// ---------------------------------------------------------------------------
// Acceptance 3: a get-admitted key page stays Protected through a scan

/// The 32 hot key pages of the `h` region read by `get`s of inline keys
/// (`Protected`; their run pages not cached), then one scan of exactly
/// the hot groups (`limit` = their keys): the scan hits each hot key page
/// and, its run pages missing, refills the group, inserting the key page
/// again. Each hot page must stay held outside S3-FIFO's queues, never be
/// admitted anew, and the protected charge must be the hot pages' plus
/// whatever key pages the scan itself admitted `Protected` (none after
/// slice 062; this guard is green before and after it).
#[test]
fn a_key_page_a_get_admitted_stays_protected_through_a_scan_of_its_group() {
    let ctx = "get-admitted key pages, then a scan of their groups";
    let s = Store::build(
        "scan-key-normal-held",
        &[
            Region::new("h", 2_000, alternating),
            Region::new("s", 2_000, quarter_runs),
        ],
    );
    let id = object_id(&s);
    let hot = hot_keys(&s, ctx);
    let groups: Vec<u32> = hot.iter().map(|(k, _)| s.group(k)).collect();
    for w in groups.windows(2) {
        assert_eq!(
            w[1],
            w[0] + 1,
            "{ctx}: test bug: hot groups not consecutive"
        );
    }
    let first = s.keys_of(groups[0])[0].clone();
    let n: usize = groups.iter().map(|&g| s.keys_of(g).len()).sum();
    let (db, log) = s.open(opts(None), ctx);
    for (k, _) in &hot {
        get_logged(&db, &log, &s, k, ctx);
    }
    let pinned = HOT_GROUPS as u64 * PAGE_COST;
    assert_eq!(
        db.cache_protected_usage(),
        pinned,
        "{ctx}: test bug: the gets did not protect exactly the {HOT_GROUPS} hot key pages"
    );

    let pages = db.page_cache().expect("a block cache");
    pages.trace_start();
    g3c_util::check_scan(&db, &s.model, &first, None, n, ctx);
    let trace = pages.trace_take();
    log.take();
    let m = by_key(&trace, id);

    let mut refills = 0;
    for (_, kp) in &hot {
        let evs = m.get(&key_index(*kp)).cloned().unwrap_or_default();
        assert!(
            !evs.is_empty(),
            "{ctx}: test bug: the scan did not reach hot key page {kp}"
        );
        for e in &evs {
            match e {
                TraceKind::Hit => {}
                TraceKind::Insert(_, InsertOutcome::Held) => refills += 1,
                other => panic!(
                    "{ctx}: hot key page {kp}: the scan's event {other:?} (all: {evs:?}): a \
                     held key page must stay as it is"
                ),
            }
        }
        assert_eq!(
            pages.s3fifo_place(id, key_index(*kp)),
            None,
            "{ctx}: hot key page {kp} moved onto S3-FIFO's queues"
        );
    }
    // Key pages other than the hot ones the scan admitted `Protected`
    // (today: any it reached past the hot groups; after slice 062: none).
    let scan_protected = m
        .iter()
        .filter(|(i, _)| *i & 3 == 0 && !hot.iter().any(|(_, kp)| key_index(*kp) == **i))
        .flat_map(|(_, v)| v.iter())
        .filter(|k| {
            matches!(
                k,
                TraceKind::Insert(_, InsertOutcome::Admitted(Priority::Protected))
            )
        })
        .count() as u64;
    let protected = db.cache_protected_usage();
    println!(
        "{ctx}: {refills} refills of hot key pages; {scan_protected} other key pages admitted \
         Protected; {protected} B protected"
    );
    // Review round 1 (L2): the held-insert path is what this test is
    // about; a scan that only hit the hot key pages would not exercise it.
    assert!(
        refills > 0,
        "{ctx}: test bug: the scan inserted no hot key page again (0 refills), so the \
         held-insert path went unexercised"
    );
    assert_eq!(
        protected,
        pinned + scan_protected * PAGE_COST,
        "{ctx}: the protected charge after the scan is not the {HOT_GROUPS} hot key pages' \
         ({pinned} B) plus the {scan_protected} the scan admitted Protected"
    );
    assert_eq!(
        hits(&db, &log, &s, &hot, ctx),
        HOT_GROUPS as u64,
        "{ctx}: a hot key page left the cache"
    );
    assert_charge(&db, SCAN_CACHE, &format!("{ctx}: at the end"));
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}
