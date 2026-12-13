//! Slice 044a, acceptance 3: **corruption stays `Corruption`: never a
//! panic, never a wrong value.**
//!
//! - **A bad key page in a whole-group read**
//!   ([`a_bad_key_page_in_a_whole_group_read_admits_nothing_from_that_read`]):
//!   every `get` of its group is `Corruption`, and the read admits nothing
//!   (no page of it: not the key page, not a run page).
//! - **A bad needed run page**
//!   ([`a_bad_needed_run_page_fails_the_get_and_is_never_admitted`]): a
//!   `get` whose value lies on it is `Corruption` and the page is never
//!   resident; every key of the same group whose value lies elsewhere (or
//!   inline, or a tombstone) still reads, before and after.
//! - **A bad read-through page**
//!   ([`a_bad_read_through_page_does_not_fail_a_get_that_does_not_need_it`],
//!   also a canary target): a `get` that does not need it succeeds and
//!   leaves it non-resident; a later `get` that needs it fails.
//! - **Anywhere** ([`a_flipped_byte_anywhere_fails_exactly_the_gets_that_need_its_page`]):
//!   seeded flips of any byte of any page of the group and large regions,
//!   at a seeded gap; every key around: `Ok` with the model's answer when
//!   the bad page is neither a key page the lookup visits nor a page its
//!   value needs, `Corruption` when it is (large-region pages: `Ok` with
//!   the model's answer or `Corruption`); the bad page never resident.
//! - **Engine level** ([`engine_bad_pages_are_corruption_and_never_cached`]):
//!   the same three cases through `Db::get` on a reopened store with a
//!   flipped table file.
//!
//! On a read-through page, which needs no `get` of the group, the rule
//! is "not verified": that a bad one does not fail the `get` is what the
//! slice asks. A bad key page fails the `get` that reads it, whatever the
//! value's pages.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;

use std::collections::BTreeSet;
use std::sync::Arc;

use gluon_storage::Db;
use gluon_storage::Error;
use gluon_storage::fs::{Fs, SimRng};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::table2::ValueLoc;

use g3d_util::{LogFs, PageClass2};
use g5_util::engine::*;
use g5_util::*;

#[test]
fn a_bad_read_through_page_does_not_fail_a_get_that_does_not_need_it() {
    named::a_bad_read_through_page_does_not_fail_a_get_that_does_not_need_it();
}

/// Offsets flipped in a page: the first byte, inside the header, the
/// middle, the last byte K1 covers, and the trailer.
const OFFSETS: [u64; 5] = [0, 77, 2_048, 4_087, 4_095];

#[test]
fn a_bad_key_page_in_a_whole_group_read_admits_nothing_from_that_read() {
    for g in GAPS {
        let base = small_runs(usize::from(g) + 1);
        let groups = base.groups_with_run(u64::from(g) + 1);
        assert!(groups.len() >= 4, "{}: test bug", base.name);
        for &o in groups.iter().step_by(groups.len() / 3) {
            let p = base.geo.page[o as usize];
            let keys = base.keys_of(o);
            let next = base.keys_of(o + 1);
            for at in OFFSETS {
                let fx = base.flipped(u64::from(p) * PS + at, 0x01);
                let ctx = format!("{}: key page {p} of group {o} bad, gap {g}", fx.name);
                let mut cache = G5Cache::new();
                for k in keys.iter().step_by(3) {
                    let got = run_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
                    assert!(
                        matches!(got.result, Err(Error::Corruption(_))),
                        "{ctx}: get {}: want Corruption, got {:?}",
                        show(k),
                        got.result.as_ref().map(|f| f.map(|f| f.seq))
                    );
                    assert!(
                        got.inserts.is_empty(),
                        "{ctx}: get {}: the failed read admitted {:?}",
                        show(k),
                        got.inserts
                    );
                }
                assert!(cache.resident().is_empty(), "{ctx}: the cache holds pages");
                // The next group still reads.
                for k in next.iter().take(3) {
                    let got = run_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
                    assert!(
                        ok_or_corruption(&fx, &got, k, MAX_SEQ, &ctx),
                        "{ctx}: get {} of the next group failed",
                        show(k)
                    );
                }
            }
        }
    }
}

#[test]
fn a_bad_needed_run_page_fails_the_get_and_is_never_admitted() {
    for g in GAPS {
        for r in [usize::from(g) + 1, usize::from(g) + 2] {
            let base = small_runs(r);
            let groups = base.groups_with_run(r as u64);
            for &o in groups.iter().step_by((groups.len() / 3).max(1)) {
                let p = base.geo.page[o as usize];
                for j in [1, r as u32] {
                    let q = p + j;
                    let keys = base.keys_of(o);
                    let needs: Vec<bool> = keys
                        .iter()
                        .map(|k| {
                            base.locate(k, MAX_SEQ)
                                .found
                                .is_some_and(|f| needed_pages(&f).contains(&q))
                        })
                        .collect();
                    assert!(needs.iter().any(|&n| n), "test bug: no key needs page {q}");
                    let fx = base.flipped(u64::from(q) * PS + 1_000, 0x80);
                    let ctx = format!("{}: run page {q} of group {o} bad, gap {g}", fx.name);
                    // Twice over the group: cold, then with what the first
                    // pass admitted.
                    let mut cache = G5Cache::new();
                    for pass in 0..2 {
                        for (k, &need) in keys.iter().zip(&needs) {
                            let ctx = format!("{ctx}: pass {pass}, get {}", show(k));
                            let got = run_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
                            let ok = ok_or_corruption(&fx, &got, k, MAX_SEQ, &ctx);
                            assert_eq!(
                                ok, !need,
                                "{ctx}: Ok iff the value does not lie on page {q} \
                                 (needs it: {need})"
                            );
                            assert!(
                                !cache.holds(q, PageClass2::Run),
                                "{ctx}: the bad page {q} is resident"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// The pages a `get` of `key` must read and verify itself when nothing is
/// cached: the key pages it visits and the pages its value lies on (the
/// large extent for a large value), from the intact table.
fn pages_needed(base: &Fixture, key: &[u8]) -> (BTreeSet<u32>, BTreeSet<u32>) {
    let loc = base.locate(key, MAX_SEQ);
    let mut group: BTreeSet<u32> = loc
        .visited
        .iter()
        .map(|&o| base.geo.page[o as usize])
        .collect();
    let mut large = BTreeSet::new();
    if let Some(f) = &loc.found {
        group.extend(needed_pages(f));
        if let ValueLoc::Large(r) = f.value {
            let (first, n) = large_extent(base.oracle.footer().large_first, r.first_page, r.len);
            large.extend(first..first + n as u32);
        }
    }
    (group, large)
}

#[test]
fn a_flipped_byte_anywhere_fails_exactly_the_gets_that_need_its_page() {
    let bases: Vec<Fixture> = [1usize, 2, 3, 5, 6].into_iter().map(small_runs).collect();
    for seed in g5_seeds(20) {
        let mut rng = SimRng::new(seed ^ 0x0044_ACC0_0000);
        let base = &bases[rng.below(bases.len() as u64) as usize];
        let g = [0u8, 1, 2, 4][rng.below(4) as usize];
        let f = base.oracle.footer();
        let large = rng.below(5) == 0 && f.large_pages > 0;
        let page = if large {
            f.large_first + rng.below(u64::from(f.large_pages)) as u32
        } else {
            rng.below(u64::from(f.group_pages)) as u32
        };
        let at = rng.below(PS);
        let mask = 1u8 << rng.below(8);
        let fx = base.flipped(u64::from(page) * PS + at, mask);
        let ctx = format!(
            "seed {seed}: {}, page {page} byte {at} ^ {mask:#04x}, gap {g}",
            fx.name
        );
        // The keys of the group holding the page and of its neighbours, or
        // every large key.
        let keys: Vec<Vec<u8>> = if large {
            keys_where(base, |f| matches!(f.value, ValueLoc::Large(_)))
                .into_iter()
                .map(|(_, k)| k)
                .collect()
        } else {
            let o = base.geo.group_holding(page);
            let lo = o.saturating_sub(1);
            let hi = (o + 1).min(base.geo.groups() - 1);
            (lo..=hi).flat_map(|o| base.keys_of(o)).collect()
        };
        let mut cache = G5Cache::new();
        for pass in 0..2 {
            for k in &keys {
                let ctx = format!("{ctx}: pass {pass}, get {}", show(k));
                let (group, ext) = pages_needed(base, k);
                let got = run_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
                let ok = ok_or_corruption(&fx, &got, k, MAX_SEQ, &ctx);
                if group.contains(&page) {
                    assert!(!ok, "{ctx}: the lookup needs the bad page: want Corruption");
                } else if !ext.contains(&page) {
                    assert!(ok, "{ctx}: the get does not need the bad page: want Ok");
                }
                assert!(
                    !cache.holds(page, PageClass2::Key) && !cache.holds(page, PageClass2::Run),
                    "{ctx}: the bad page is resident"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Engine level

/// `s`'s store with byte `at` of its table XORed with `mask`, on a copy
/// of its file system (`SimFs::fork`: `s` keeps running), opened at gap
/// `g`.
fn flipped_db(s: &g4_util::Store, at: u64, mask: u8, g: u8, ctx: &str) -> (Db, LogFs) {
    let sim = s.sim.fork();
    let path = g3c_util::table_path(s.live.meta.number);
    let mut b = sim.read_all(&path).unwrap();
    b[at as usize] ^= mask;
    sim.remove(&path).unwrap();
    let mut f = sim.create(&path).unwrap();
    f.append(&b).unwrap();
    f.sync().unwrap();
    sim.sync_dir(g3c_util::dir()).unwrap();
    let log = LogFs::over(Arc::new(sim));
    let db = Db::open(log.arc(), g3c_util::dir(), gap_opts(8 << 20, g))
        .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    db.check_table_cache()
        .unwrap_or_else(|e| panic!("{ctx}: load: {e}"));
    (db, log)
}

fn get_is_corruption(db: &Db, k: &[u8], ctx: &str) {
    match db.get(k) {
        Err(Error::Corruption(_)) => {}
        other => panic!(
            "{ctx}: get {}: want Corruption, got {:?}",
            show(k),
            other.map(|v| v.map(|v| v.len()))
        ),
    }
}

fn get_is_ok(db: &Db, s: &g4_util::Store, k: &[u8], ctx: &str) {
    let got = db
        .get(k)
        .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
    assert!(
        got.as_ref() == s.model.get(k),
        "{ctx}: get {}: a wrong value",
        show(k)
    );
}

#[test]
fn engine_bad_pages_are_corruption_and_never_cached() {
    let s = mixed_store("engine corruption");
    for g in [1u8, 4] {
        // Groups read whole at g, with an inline key and a key whose value
        // lies on the last run page.
        let mut cases = 0;
        for o in 0..s.geo.groups() {
            let run = s.geo.len[o as usize] - 1;
            if run == 0 || run > u64::from(g) + 1 {
                continue;
            }
            let p = s.geo.page[o as usize];
            let q = p + run as u32;
            let keys = s.keys_of(o);
            let Some(inline) = keys
                .iter()
                .find(|k| s.model.contains_key(*k) && s.inline(k))
            else {
                continue;
            };
            let Some(needs_q) = keys
                .iter()
                .find(|k| s.model.contains_key(*k) && s.needed(k).contains(&q))
            else {
                continue;
            };
            cases += 1;
            if cases > 6 {
                break;
            }
            // A bad read-through page.
            let ctx = format!("engine, gap {g}, group {o}: run page {q} bad");
            let (db, _log) = flipped_db(&s, u64::from(q) * PS + 333, 0x04, g, &ctx);
            get_is_ok(&db, &s, inline, &ctx);
            assert_eq!(
                db.cache_entries(),
                1,
                "{ctx}: only the key page admitted by the inline get"
            );
            get_is_corruption(&db, needs_q, &ctx);
            get_is_corruption(&db, needs_q, &format!("{ctx} (again)"));
            get_is_ok(&db, &s, inline, &ctx);
            db.close().unwrap();
            // A bad key page.
            let ctx = format!("engine, gap {g}, group {o}: key page {p} bad");
            let (db, _log) = flipped_db(&s, u64::from(p) * PS + 2_000, 0x40, g, &ctx);
            for k in keys.iter().filter(|k| s.model.contains_key(*k)).take(4) {
                get_is_corruption(&db, k, &ctx);
                assert_eq!(db.cache_entries(), 0, "{ctx}: a failed read admitted pages");
            }
            db.close().unwrap();
        }
        assert!(cases >= 3, "gap {g}: test bug: {cases} cases");
    }
}
