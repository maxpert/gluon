//! Slice 043, acceptance 3: **a hot set of key pages keeps at least 95% of
//! its hits through a scan of 10× the cache** (at `key_page_share` 100%,
//! set explicitly: slice 061 made the default 50, and `kps_default.rs`
//! runs this workload at the default).
//!
//! The store (one L0 table, `C` = 512) has two regions:
//!
//! - `h`: keys whose values alternate 1,500 B (run values) and 100 B
//!   (inline), so every group has a run (its key page is of the `Key`
//!   class of design 04 §2.3, protected on admission) and each odd key is
//!   answered from its key page alone;
//! - `s`: keys of 1,500 B values, whose groups take at least ten times the
//!   cache (2 MiB).
//!
//! The hot set is the key pages of up to 32 `h` groups (about 3% of the
//! cache by count). It is read until every one of its `get`s is a hit; then
//! the `s` region is scanned (one `Db::scan`, or YCSB-E-style scans of 100
//! entries walking the region); then the hot set is read again, and its
//! hits counted: a hit is a `get` that reads no page (an inline hot key) or
//! does not read its key page (a run-valued hot key, whose run page may
//! go: run pages are `Normal` and the scan's `Low`, and the slice protects
//! only key pages).
//!
//! The scan's key pages are protected too (Contents 2: "key page on a
//! point read or scan: Protected"); with 1,500 B values they are about
//! 1/60 of its pages, so the hot set and every key page the scan touches
//! fit well inside the cache, and at 100% none of them may be evicted by
//! run pages.
//!
//! On `main` (CLOCK, every page alike) the scan sweeps the hand round the
//! cache about ten times, and the hot set, not touched meanwhile, is gone:
//! these fail with about 0% of the hits kept.

mod g3c_util;
mod g3d_util;
mod g4_util;

use g3c_util::show;
use g4_util::*;

const CACHE: u64 = 2 << 20;
const HOT_GROUPS: usize = 32;

/// [`read_opts`] at an explicit `key_page_share` of 100, the share this
/// target was written for (slice 043's default; slice 061 made the default
/// 50, which `kps_default.rs` tests).
fn opts_at_full_share(cache: u64) -> gluon_storage::Options {
    let mut o = read_opts(cache);
    o.key_page_share = 100;
    o
}

fn store() -> Store {
    let s_keys = (10 * CACHE as usize / RUN_LEN) * 21 / 20;
    let s = Store::build(
        "scan-hot",
        &[
            Region::new("h", 2_000, alternating),
            Region::new("s", s_keys, all_run),
        ],
    );
    let scan_bytes = s.region_bytes("s");
    assert!(
        scan_bytes >= 10 * CACHE,
        "test bug: the scanned region is {scan_bytes} B, under 10x the cache"
    );
    s
}

/// The hot keys: one per `h` group with a run; inline (`inline` true) or
/// run-valued keys.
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
fn hits(
    db: &gluon_storage::Db,
    log: &g3d_util::LogFs,
    s: &Store,
    hot: &[(Vec<u8>, u32)],
    ctx: &str,
) -> u64 {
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

fn hot_set_through_a_scan(inline: bool, scan: Scan) {
    let s = store();
    let ctx = format!(
        "scan-hot ({} hot keys, {scan:?} scan, cache {CACHE} B)",
        if inline { "inline" } else { "run-valued" }
    );
    let (db, log) = s.open(opts_at_full_share(CACHE), &ctx);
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
    assert_charge(&db, CACHE, &format!("{ctx}: before the scan"));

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
    assert_charge(&db, CACHE, &format!("{ctx}: after the scan"));

    let after = hits(&db, &log, &s, &hot, &ctx);
    assert!(
        after * 100 >= before * 95,
        "{ctx}: the hot set kept {after} of its {before} key-page hits through a scan of \
         {} B ({:.1}x the cache): under 95%",
        s.region_bytes("s"),
        s.region_bytes("s") as f64 / CACHE as f64
    );
    assert_charge(&db, CACHE, &format!("{ctx}: at the end"));
}

/// Inline hot keys (a hit reads nothing), one scan of the region.
#[test]
fn hot_key_pages_keep_their_hits_through_a_scan_of_10x_the_cache() {
    hot_set_through_a_scan(true, Scan::Whole);
}

/// Inline hot keys, the region walked by scans of 100 entries.
#[test]
fn hot_key_pages_keep_their_hits_through_short_scans_of_10x_the_cache() {
    hot_set_through_a_scan(true, Scan::Short);
}

/// Run-valued hot keys: only the key page's hit is counted (the run page
/// is `Normal` and may go).
#[test]
fn hot_key_pages_of_run_values_keep_their_hits_through_a_scan_of_10x_the_cache() {
    hot_set_through_a_scan(false, Scan::Whole);
}
