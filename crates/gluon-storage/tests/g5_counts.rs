//! Slice 044a, acceptance 1 (the `get` rows) and Contents 1: **exact reads,
//! pages and verifications of a cold `get`** (design 04 §3.5's device
//! table), at `g` = 0, 1 and 4, each for groups whose run is `g` + 1 and
//! `g` + 2 pages.
//!
//! **Table level** (`Table2::get_value_gap` through `g5_util::G5Cache`, the
//! reads from `g3d_util::LogFs` over `SimFs`). Exact runs come from
//! `BuilderConfig::run_cap_pages` (`R`) and `small_value_max` (`S`):
//! `g5_util::small_runs(R)` holds groups whose run is exactly `R` pages.
//! One test per row of the slice's table, each asserting the row's numbers
//! literally, plus [`every_cold_get_follows_the_rule`] (every key of every
//! fixture against `g5_util::expect_get`). Every check also asserts:
//! `page_checks` grows by exactly the pages admitted (1 plus the needed run
//! pages on a cold row), the pages admitted are exactly the key page and
//! the needed run pages (each once, the key page `Protected` when its group
//! has a run, else `Normal`, run pages `Normal`), and the cache holds
//! exactly what it held plus those.
//!
//! **Engine level** (`Db::get` over `LogFs`, the store's one L0 table of
//! mixed groups, `g4_util::Store`, its runs from `Geometry`):
//! [`engine_cold_gets_follow_the_rule`] at each gap: reads, cache entries
//! added and verifications per `get`, exactly; a repeated `get` reads
//! nothing; filter-negative keys read nothing.
//!
//! **Options** (Contents 1): `read_gap_pages` defaults to 1 and accepts
//! `0..=63`, anything else is `InvalidArgument`; the writer's run cap is
//! `R = min(g + 1, 64)`, so the default writes what `g` = 1 writes.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;

use std::collections::BTreeSet;
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::table2::ValueLoc;
use gluon_storage::{Db, Error, Options};

use g3d_util::{Geometry, PageClass2};
use g5_util::engine::*;
use g5_util::*;

// ---------------------------------------------------------------------------
// Rows run in g5_util::named (also the canaries' targets)

#[test]
fn cold_inline_group_read_verifies_and_admits_only_the_key_page() {
    named::cold_inline_group_read_verifies_and_admits_only_the_key_page();
}

#[test]
fn cold_run_group_read_admits_the_key_page_and_the_needed_run_pages() {
    named::cold_run_group_read_admits_the_key_page_and_the_needed_run_pages();
}

// ---------------------------------------------------------------------------
// Table level, row by row

/// The two fixtures of gap `g`: runs of `g` + 1 and `g` + 2 pages.
fn fixtures(g: u8) -> [Fixture; 2] {
    [
        small_runs(usize::from(g) + 1),
        small_runs(usize::from(g) + 2),
    ]
}

/// Row "Run, 1 or 2 pages; key page cached": one read of the value's 1 or
/// 2 pages, both admitted and verified.
#[test]
fn key_page_cached_run_value_reads_its_one_or_two_pages_in_one_read() {
    for g in GAPS {
        for fx in fixtures(g) {
            let donor = fx.donor();
            let (mut one, mut two) = (0, 0);
            let keys = keys_where(&fx, is_run);
            for (o, k) in &keys {
                let ctx = format!("{}: key page cached, group {o}", fx.name);
                let p = fx.geo.page[*o as usize];
                let need = needed_pages(&fx.locate(k, MAX_SEQ).found.unwrap());
                let mut cache = G5Cache::new();
                donor.seed(&mut cache, [(p, PageClass2::Key)]);
                let x = check_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
                assert_eq!(
                    x.reads,
                    vec![(need[0], need.len() as u64)],
                    "{ctx}: one read of the value's pages"
                );
                match need.len() {
                    1 => one += 1,
                    2 => two += 1,
                    _ => {}
                }
            }
            // A run of one page holds no value across two.
            let two_ok = two >= 3 || fx.config.run_cap_pages == 1;
            assert!(
                one >= 3 && two_ok,
                "{}: test bug: {one} one-page and {two} two-page values",
                fx.name
            );
        }
    }
}

/// Row "Run, 3 pages, middle one cached; key page cached": 2 reads of one
/// page each at `g` = 0; at `g` ≥ 1 one read of 3 pages, the middle one's
/// bytes dropped unchecked (2 verifications, 2 pages admitted).
#[test]
fn three_page_value_with_the_middle_page_cached() {
    let fx = big_runs();
    let donor = fx.donor();
    let keys: Vec<(u32, Vec<u8>)> = keys_where(&fx, |f| run_pages_of(f) == 3);
    assert!(
        keys.len() >= 10,
        "test bug: {} three-page values",
        keys.len()
    );
    for g in GAPS {
        for (o, k) in &keys {
            let ctx = format!("{}: 3-page value, middle cached, group {o}", fx.name);
            let p = fx.geo.page[*o as usize];
            let need = needed_pages(&fx.locate(k, MAX_SEQ).found.unwrap());
            let (a, b, c) = (need[0], need[1], need[2]);
            let mut cache = G5Cache::new();
            donor.seed(&mut cache, [(p, PageClass2::Key), (b, PageClass2::Run)]);
            let x = check_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
            let mut reads = x.reads.clone();
            reads.sort_unstable();
            if g == 0 {
                assert_eq!(reads, vec![(a, 1), (c, 1)], "{ctx}: two reads at gap 0");
            } else {
                assert_eq!(reads, vec![(a, 3)], "{ctx}: one read of 3 pages at gap {g}");
            }
            assert_eq!(
                x.admitted,
                BTreeSet::from([(a, PageClass2::Run), (c, PageClass2::Run)]),
                "{ctx}: the two missing pages admitted"
            );
        }
    }
}

/// Row "Run, group run `g` + 2; cold": 2 reads: the key page alone, then
/// the value's 1 or 2 pages in one read.
#[test]
fn cold_group_of_run_g_plus_2_reads_the_key_page_then_the_value() {
    for g in GAPS {
        let fx = small_runs(usize::from(g) + 2);
        let groups: BTreeSet<u32> = fx.groups_with_run(u64::from(g) + 2).into_iter().collect();
        let keys: Vec<(u32, Vec<u8>)> = keys_where(&fx, is_run)
            .into_iter()
            .filter(|(o, _)| groups.contains(o))
            .collect();
        assert!(
            keys.len() >= 20,
            "{}: test bug: {} keys",
            fx.name,
            keys.len()
        );
        for (o, k) in keys.iter().step_by(keys.len() / 20) {
            let ctx = format!("{}: cold, group {o} (run {})", fx.name, g + 2);
            let p = fx.geo.page[*o as usize];
            let need = needed_pages(&fx.locate(k, MAX_SEQ).found.unwrap());
            let mut cache = G5Cache::new();
            let x = check_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
            assert_eq!(
                x.reads,
                vec![(p, 1), (need[0], need.len() as u64)],
                "{ctx}: the key page, then the value"
            );
        }
    }
}

/// Row "Run, all run pages of the group cached; key page cold", for runs
/// of `g` + 1 and `g` + 2: one read of the key page alone.
#[test]
fn cold_key_page_with_every_run_page_cached_reads_one_page() {
    for g in GAPS {
        for fx in fixtures(g) {
            let donor = fx.donor();
            for run in [u64::from(g) + 1, u64::from(g) + 2] {
                let groups: BTreeSet<u32> = fx.groups_with_run(run).into_iter().collect();
                let keys: Vec<(u32, Vec<u8>)> = keys_where(&fx, is_run)
                    .into_iter()
                    .filter(|(o, _)| groups.contains(o))
                    .collect();
                for (o, k) in keys.iter().step_by((keys.len() / 10).max(1)) {
                    let ctx = format!("{}: run pages cached, group {o} (run {run})", fx.name);
                    let p = fx.geo.page[*o as usize];
                    let mut cache = G5Cache::new();
                    donor.seed(
                        &mut cache,
                        (1..=run as u32).map(|j| (p + j, PageClass2::Run)),
                    );
                    let x = check_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
                    assert_eq!(x.reads, vec![(p, 1)], "{ctx}: the key page alone");
                    assert_eq!(
                        x.admitted,
                        BTreeSet::from([(p, PageClass2::Key)]),
                        "{ctx}: the key page alone admitted"
                    );
                }
            }
        }
    }
}

/// Ruling 2: a short-run miss with some run pages cached reads from the
/// key page up to the last run page not cached.
#[test]
fn a_short_run_miss_reads_up_to_the_last_run_page_not_cached() {
    for g in [1u8, 4] {
        let fx = small_runs(usize::from(g) + 1);
        let donor = fx.donor();
        let run = u64::from(g) + 1;
        let groups: BTreeSet<u32> = fx.groups_with_run(run).into_iter().collect();
        let keys: Vec<(u32, Vec<u8>)> = keys_where(&fx, is_inline)
            .into_iter()
            .filter(|(o, _)| groups.contains(o))
            .collect();
        assert!(keys.len() >= 4, "{}: test bug", fx.name);
        for (o, k) in keys.iter().step_by(keys.len() / 4) {
            let p = fx.geo.page[*o as usize];
            let last = p + run as u32;
            // The last run page cached: the read stops before it.
            let ctx = format!("{}: group {o}, last run page cached", fx.name);
            let mut cache = G5Cache::new();
            donor.seed(&mut cache, [(last, PageClass2::Run)]);
            let x = check_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
            assert_eq!(x.reads, vec![(p, run)], "{ctx}");
            // The first run page cached: the read still covers the group.
            let ctx = format!("{}: group {o}, first run page cached", fx.name);
            let mut cache = G5Cache::new();
            donor.seed(&mut cache, [(p + 1, PageClass2::Run)]);
            let x = check_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
            assert_eq!(x.reads, vec![(p, run + 1)], "{ctx}");
        }
    }
}

/// Row "Run, 65,536 B; cold": 2 reads: the key page, then 16 or 17 pages.
#[test]
fn cold_65536_byte_value_reads_the_key_page_then_16_or_17_pages() {
    let fx = max_runs();
    let keys = keys_where(&fx, |f| match f.value {
        ValueLoc::Run { start, end } => end - start == 65_536,
        _ => false,
    });
    assert!(
        keys.len() >= 8,
        "test bug: {} values of 65,536 B",
        keys.len()
    );
    for g in GAPS {
        let (mut p16, mut p17) = (0, 0);
        for (o, k) in &keys {
            let ctx = format!("{}: 65,536 B, group {o}", fx.name);
            let p = fx.geo.page[*o as usize];
            let need = needed_pages(&fx.locate(k, MAX_SEQ).found.unwrap());
            let mut cache = G5Cache::new();
            let x = check_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
            assert_eq!(
                x.reads,
                vec![(p, 1), (need[0], need.len() as u64)],
                "{ctx}: the key page, then the value in one read"
            );
            match need.len() {
                16 => p16 += 1,
                17 => p17 += 1,
                n => panic!("{ctx}: test bug: {n} pages"),
            }
        }
        assert!(
            p16 >= 1 && p17 >= 1,
            "test bug: {p16} of 16 pages, {p17} of 17"
        );
    }
}

/// Row "Inline, group run 0; cold": one read of one page.
#[test]
fn cold_inline_group_of_run_0_reads_one_page() {
    let fx = inline_only();
    assert!(
        fx.geo.len.iter().all(|&l| l == 1),
        "test bug: a group with a run"
    );
    for g in GAPS {
        for (o, k) in keys_where(&fx, is_inline).iter().step_by(7) {
            let ctx = format!("{}: group {o}", fx.name);
            let p = fx.geo.page[*o as usize];
            let mut cache = G5Cache::new();
            let x = check_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
            assert_eq!(x.reads, vec![(p, 1)], "{ctx}");
        }
    }
}

/// Row "Large; cold": 2 reads: the key page or the whole group by the
/// rule, then the extent.
#[test]
fn cold_large_value_reads_the_group_by_the_rule_then_the_extent() {
    for g in GAPS {
        for fx in fixtures(g) {
            let keys = keys_where(&fx, |f| matches!(f.value, ValueLoc::Large(_)));
            assert!(
                keys.len() >= 8,
                "{}: test bug: {} large values",
                fx.name,
                keys.len()
            );
            let mut whole = 0;
            for (o, k) in &keys {
                let ctx = format!("{}: large value, group {o}", fx.name);
                let p = fx.geo.page[*o as usize];
                let run = fx.geo.len[*o as usize] - 1;
                let f = fx.locate(k, MAX_SEQ).found.unwrap();
                let ValueLoc::Large(r) = f.value else {
                    unreachable!()
                };
                let ext = large_extent(fx.oracle.footer().large_first, r.first_page, r.len);
                let mut cache = G5Cache::new();
                let x = check_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
                let first = if run <= u64::from(g) + 1 {
                    whole += 1;
                    (p, run + 1)
                } else {
                    (p, 1)
                };
                assert_eq!(x.reads, vec![first, ext], "{ctx}");
                assert_eq!(
                    x.admitted,
                    BTreeSet::from([(p, PageClass2::Key)]),
                    "{ctx}: the key page alone admitted"
                );
            }
            let want_whole = fx.config.run_cap_pages <= usize::from(g) + 1;
            assert!(
                (whole > 0) == want_whole,
                "{}: test bug: {whole} large values in groups read whole",
                fx.name
            );
        }
    }
}

/// Row "Tombstone; absent past the filter; cold": one read: the key page,
/// or the whole group when its run is at most `g` + 1. Only the key page
/// is verified and admitted.
#[test]
fn cold_tombstones_and_absent_keys_read_the_key_page_or_the_group() {
    for g in GAPS {
        for fx in fixtures(g) {
            let mut keys: Vec<Vec<u8>> = Vec::new();
            for e in fx
                .entries
                .iter()
                .filter(|e| e.kind == gluon_storage::key::Kind::Tombstone)
            {
                keys.push(e.key.clone());
                let mut a = e.key.clone();
                a.push(0);
                keys.push(a);
            }
            let (mut whole, mut alone) = (0, 0);
            for k in keys.iter().step_by(3) {
                let ctx = format!("{}: tombstone or absent", fx.name);
                let loc = fx.locate(k, MAX_SEQ);
                let Some(&o) = loc.visited.last() else {
                    // Past the table's last key: no key page, no read.
                    let mut cache = G5Cache::new();
                    let x = check_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
                    assert!(x.reads.is_empty(), "{ctx}: reads past the last key");
                    continue;
                };
                let p = fx.geo.page[o as usize];
                let run = fx.geo.len[o as usize] - 1;
                let mut cache = G5Cache::new();
                let x = check_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
                if loc.visited.len() == 1 {
                    let want = if run <= u64::from(g) + 1 {
                        whole += 1;
                        (p, run + 1)
                    } else {
                        alone += 1;
                        (p, 1)
                    };
                    assert_eq!(x.reads, vec![want], "{ctx}");
                    assert_eq!(
                        x.admitted,
                        BTreeSet::from([(p, PageClass2::Key)]),
                        "{ctx}: the key page alone admitted"
                    );
                }
            }
            assert!(whole + alone >= 20, "{}: test bug", fx.name);
        }
    }
}

/// Row "Filter-negative; everything cached; any": a `get` of anything on
/// a cache holding every page reads nothing, verifies nothing, admits
/// nothing.
#[test]
fn everything_cached_reads_and_verifies_nothing() {
    for g in GAPS {
        for fx in fixtures(g).into_iter().chain([big_runs(), max_runs()]) {
            let donor = fx.donor();
            let mut cache = G5Cache::new();
            donor.seed(&mut cache, donor.pages.keys().copied());
            let mut keys: Vec<(Vec<u8>, u64)> =
                fx.entries.iter().map(|e| (e.key.clone(), e.seq)).collect();
            for e in fx.entries.iter().step_by(5) {
                let mut a = e.key.clone();
                a.push(1);
                keys.push((a, MAX_SEQ));
            }
            for (k, s) in &keys {
                let ctx = format!("{}: everything cached", fx.name);
                let x = check_get(&fx, &mut cache, k, *s, g, &ctx);
                let large = x.reads.len() == 1
                    && x.reads[0].0 >= fx.oracle.footer().large_first
                    && fx.oracle.footer().large_pages > 0;
                assert!(
                    x.reads.is_empty() || large,
                    "{ctx}: reads {:?} (only a large extent may be read)",
                    x.reads
                );
                assert!(x.admitted.is_empty(), "{ctx}");
            }
        }
    }
}

/// Every key (and every version, at its own seq) of every fixture, each on
/// a cold cache, at each gap, against the rule. Also tallies the paths, so
/// a fixture that stops reaching one is a test failure.
#[test]
fn every_cold_get_follows_the_rule() {
    for g in GAPS {
        let mut fxs: Vec<Fixture> = fixtures(g).into();
        fxs.push(big_runs());
        fxs.push(max_runs());
        fxs.push(inline_only());
        let mut paths = Paths::default();
        for fx in &fxs {
            for (i, e) in fx.entries.iter().enumerate() {
                let ctx = format!("{}: entry {i}, cold", fx.name);
                let mut cache = G5Cache::new();
                let x = check_get(fx, &mut cache, &e.key, e.seq, g, &ctx);
                paths.add(&x, &fx.geo);
            }
        }
        assert!(
            paths.whole_group > 100
                && paths.with_read_through > 50
                && paths.key_alone_with_run > 100
                && paths.multi_page_value_reads > 20,
            "gap {g}: test bug: paths {paths:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Engine level

/// `Db::get` on a cold 8 MiB cache (nothing evicted), at each gap: for
/// every group, its first key, a middle key, its last key and an absent
/// key next to the first; each against the rule (reads, entries added,
/// verifications). A repeated `get` reads nothing.
#[test]
fn engine_cold_gets_follow_the_rule() {
    let s = mixed_store("engine counts");
    // The store has groups of run g + 1 and g + 2 at every gap.
    let mut hist = std::collections::BTreeMap::new();
    for &l in &s.geo.len {
        *hist.entry(l - 1).or_insert(0u32) += 1;
    }
    for g in GAPS {
        for run in [u64::from(g) + 1, u64::from(g) + 2] {
            let n = hist.get(&run).copied().unwrap_or(0);
            assert!(n >= 3, "test bug: {n} groups of run {run} (runs: {hist:?})");
        }
    }
    let cache = 8 << 20;
    for g in GAPS {
        let ctx0 = format!("engine, gap {g}");
        let (db, log) = s.open(gap_opts(cache, g), &ctx0);
        let mut resident: BTreeSet<(u32, PageClass2)> = BTreeSet::new();
        let mut paths = Paths::default();
        for o in 0..s.geo.groups() {
            let keys = s.keys_of(o);
            let mut probe = vec![
                keys[0].clone(),
                keys[keys.len() / 2].clone(),
                keys[keys.len() - 1].clone(),
            ];
            let mut a = keys[0].clone();
            a.push(b'~');
            probe.push(a);
            for k in &probe {
                let ctx = format!("{ctx0}: group {o} (run {})", s.geo.len[o as usize] - 1);
                let x = engine_check_get(&db, &log, &s, k, &mut resident, g, &ctx);
                paths.add(&x, &s.geo);
                let again = engine_check_get(&db, &log, &s, k, &mut resident, g, &ctx);
                assert!(again.reads.is_empty(), "{ctx}: a repeated get reads");
            }
            if o % 16 == 0 {
                g4_util::assert_charge(&db, cache, &ctx0);
            }
        }
        assert!(
            paths.whole_group > 20 && paths.key_alone_with_run > 50 && paths.no_read > 50,
            "{ctx0}: test bug: paths {paths:?}"
        );
        if g > 0 {
            assert!(paths.with_read_through > 20, "{ctx0}: test bug: {paths:?}");
        }
        db.close().unwrap();
    }
}

/// `get_at` at a snapshot follows the same rule as `get` (a store of one
/// version per key: the snapshot sees what `get` sees): the same keys in
/// the same order on a cold cache, once by `get` and once, after a
/// reopen, by `get_at`, read the same pages.
#[test]
fn engine_cold_get_at_reads_as_get() {
    let s = mixed_store("engine get_at counts");
    for g in GAPS {
        let ctx0 = format!("engine get_at, gap {g}");
        let keys: Vec<Vec<u8>> = (0..s.geo.groups())
            .step_by(3)
            .map(|o| s.keys_of(o)[0].clone())
            .collect();
        let mut by_get = Vec::new();
        {
            let (db, log) = s.open(gap_opts(8 << 20, g), &ctx0);
            for k in &keys {
                log.take();
                assert_eq!(db.get(k).unwrap().as_ref(), s.model.get(k), "{ctx0}");
                by_get.push(pages_of_reads(&log.take(), &ctx0));
            }
            db.close().unwrap();
        }
        let (db, log) = s.open(gap_opts(8 << 20, g), &ctx0);
        let snap = db.snapshot();
        for (k, want) in keys.iter().zip(&by_get) {
            log.take();
            let got = db.get_at(&snap, k).unwrap();
            assert_eq!(got.as_ref(), s.model.get(k), "{ctx0}: get_at {}", show(k));
            let reads = pages_of_reads(&log.take(), &ctx0);
            assert_eq!(&reads, want, "{ctx0}: get_at {} reads as get", show(k));
        }
        drop(snap);
        db.close().unwrap();
    }
}

// ---------------------------------------------------------------------------
// Options (Contents 1)

fn small_opts() -> Options {
    let mut o = g4_util::build_opts();
    o.inline_value_max = 0;
    o
}

/// Writes 3,000 keys of 100 B (run values at `C` = 0, within `S` = 128)
/// with `opts`; the table's geometry.
fn written_with(opts: Options, ctx: &str) -> Geometry {
    let sim = SimFs::new();
    let db = Db::open(Arc::new(sim.clone()), g3c_util::dir(), opts)
        .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    for i in 0..3_000usize {
        let k = key16(i);
        db.put(&k, &val(&k, 1, 100)).unwrap();
    }
    db.flush().unwrap();
    db.close().unwrap();
    let fs: Arc<dyn Fs> = Arc::new(sim);
    let ts = g3c_util::assert_store_v2(&fs, ctx);
    assert_eq!(ts.len(), 1, "{ctx}: one table");
    Geometry::of(&ts[0].table)
}

#[test]
fn read_gap_pages_defaults_to_1_and_accepts_0_to_63() {
    assert_eq!(Options::default().read_gap_pages, 1);
    for g in [0u8, 1, 4, 63] {
        let mut o = g4_util::build_opts();
        o.read_gap_pages = g;
        let db = Db::open(Arc::new(SimFs::new()), g3c_util::dir(), o)
            .unwrap_or_else(|e| panic!("read_gap_pages {g}: open: {e}"));
        db.close().unwrap();
    }
}

#[test]
fn read_gap_pages_above_63_is_invalid_argument() {
    for g in [64u8, 65, 128, 255] {
        let mut o = g4_util::build_opts();
        o.read_gap_pages = g;
        match Db::open(Arc::new(SimFs::new()), g3c_util::dir(), o) {
            Err(Error::InvalidArgument(_)) => {}
            Err(e) => panic!("read_gap_pages {g}: want InvalidArgument, got {e}"),
            Ok(_) => panic!("read_gap_pages {g}: want InvalidArgument, the open succeeded"),
        }
    }
}

/// The writer's run cap is `R = min(g + 1, 64)`: small values (within
/// `S`) fill groups of exactly `g` + 1 run pages, never more.
#[test]
fn the_writer_run_cap_is_g_plus_1() {
    for g in [0u8, 1, 2, 4] {
        let mut o = small_opts();
        o.read_gap_pages = g;
        let geo = written_with(o, &format!("gap {g}"));
        let runs: Vec<u64> = geo.len.iter().map(|l| l - 1).collect();
        let max = *runs.iter().max().unwrap();
        assert_eq!(
            max,
            u64::from(g) + 1,
            "gap {g}: the longest run of small values is {max} pages, want R = {}",
            g + 1
        );
        let full = runs.iter().filter(|&&r| r == u64::from(g) + 1).count();
        assert!(
            2 * full >= runs.len(),
            "gap {g}: only {full} of {} groups reach R",
            runs.len()
        );
    }
    // g = 63: R = 64, more than any group of 100 B values reaches (a key
    // page holds at most 256 entries): runs longer than g = 4's R.
    let mut o = small_opts();
    o.read_gap_pages = 63;
    let geo = written_with(o, "gap 63");
    let max = geo.len.iter().map(|l| l - 1).max().unwrap();
    assert!(
        max > 5 && max <= 64,
        "gap 63: the longest run is {max} pages"
    );
}

/// At the default the writer writes exactly what `g` = 1 writes (`R` = 2,
/// as on `main`).
#[test]
fn the_default_gap_writes_the_groups_gap_1_writes() {
    let d = written_with(small_opts(), "default");
    let mut o = small_opts();
    o.read_gap_pages = 1;
    let one = written_with(o, "gap 1");
    assert_eq!(d.page, one.page, "key pages");
    assert_eq!(d.len, one.len, "group lengths");
    assert_eq!(d.last, one.last, "group bounds");
    assert_eq!(
        d.len.iter().map(|l| l - 1).max(),
        Some(2),
        "R = 2 by default"
    );
}
