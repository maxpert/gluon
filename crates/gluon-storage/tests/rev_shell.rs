//! Slice 048b (implementer's test, R4 on shells): the reverse walk over
//! tables held as **shells** (slice 050), whose index level 0 is paged
//! through the block cache rather than resident. A reverse walk on a shell
//! descends to its last (or target) key page and steps back across index
//! level 0 pages (B4 mirrored: the page before, checked against the held
//! one). Not in the red set: the slice file says "level 0 is resident",
//! which slice 050 made untrue for shells.
//!
//! Per case, slice 050's differential data (`meta_util::named::diff_build`:
//! plain keys with inline, run and large values; two hot keys whose
//! version chains cross key pages; deletes under snapshots; `compact_all`)
//! at a metadata share that holds some or all tables as shells (`M / 2`,
//! where slice 050's reference asserts a shell; the shell charges + 64 KiB;
//! half of them), with the block cache off, cold (64 pages) and warm; and its long-key variant (1 KiB
//! keys), whose index level 0 spans many pages. Checked
//! against the model, at the latest seq and at the first and last
//! snapshots: a full reverse walk; `seek_for_prev` at random keys (present,
//! hot, absent) with `prev` steps; direction switches. And slice 050's
//! forged successor (`forge::forged_successor`: an index level 0 page whose
//! first entry no longer follows the page before's last), which a reverse
//! walk through a shell must report as `Corruption`, never a panic.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rev_shell`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod meta_util;

#[path = "meta_util/forge.rs"]
mod forge;

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use gluon_storage::table_cache::TableForm;
use gluon_storage::{DbIter, Error, IterOptions};

use meta_util::named::{DiffShape, Versions, diff_build, diff_reference, visible};
use meta_util::*;

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

/// The model's live pairs at `seq`, ascending.
fn live(m: &BTreeMap<Vec<u8>, Versions>, seq: u64) -> Pairs {
    m.iter()
        .filter_map(|(k, vs)| visible(vs, seq).map(|v| (k.clone(), v.to_vec())))
        .collect()
}

fn here(it: &DbIter<'_>) -> Option<(Vec<u8>, Vec<u8>)> {
    Some((it.key()?.to_vec(), it.value()?.to_vec()))
}

#[track_caller]
fn same(got: Option<(Vec<u8>, Vec<u8>)>, want: Option<&(Vec<u8>, Vec<u8>)>, ctx: &str) {
    assert!(
        got.as_ref() == want,
        "{ctx}: at {:?}, want {:?}",
        got.as_ref().map(|p| show(&p.0)),
        want.map(|p| show(&p.0))
    );
}

fn check(run: &named::DiffRun, seed: u64, ctx: &str) {
    let db = &run.db;
    let shells = db
        .table_charges()
        .iter()
        .filter(|c| c.form == TableForm::Shell)
        .count();
    assert!(shells > 0, "{ctx}: test bug: no table is held as a shell");
    let latest = db.snapshot();
    let reads = [
        latest.seq(),
        run.snaps.first().unwrap().seq(),
        run.snaps.last().unwrap().seq(),
    ];
    let snaps = [
        &latest,
        run.snaps.first().unwrap(),
        run.snaps.last().unwrap(),
    ];
    let mut rng = Rng::new(seed ^ 0x048B_5E11);
    let keys: Vec<&Vec<u8>> = run.model.keys().collect();
    for (seq, snap) in reads.iter().zip(snaps) {
        let ctx = format!("{ctx}, seq {seq}");
        let want = live(&run.model, *seq);
        let mut it = db
            .iter(IterOptions::default().snapshot(snap))
            .unwrap_or_else(|e| panic!("{ctx}: iter: {e}"));
        // A full reverse walk.
        it.seek_to_last()
            .unwrap_or_else(|e| panic!("{ctx}: seek_to_last: {e}"));
        for (i, w) in want.iter().rev().enumerate() {
            same(here(&it), Some(w), &format!("{ctx}: reverse entry {i}"));
            it.prev().unwrap_or_else(|e| panic!("{ctx}: prev {i}: {e}"));
        }
        assert!(!it.valid(), "{ctx}: valid past the start");
        // seek_for_prev at random keys (plain, hot, absent), then prev
        // steps and a switch back.
        let mut probes: Vec<Vec<u8>> = run.hot.clone();
        probes.extend(run.absent.iter().take(10).cloned());
        for _ in 0..20 {
            probes.push(keys[rng.below(keys.len() as u64) as usize].clone());
        }
        for p in &probes {
            let ctx = format!("{ctx}, seek_for_prev {}", show(p));
            let at = want.partition_point(|(k, _)| k.as_slice() <= p.as_slice());
            it.seek_for_prev(p).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let steps = 1 + rng.below(300) as usize;
            let mut i = at;
            for s in 0..steps {
                same(
                    here(&it),
                    i.checked_sub(1).map(|j| &want[j]),
                    &format!("{ctx}: step {s}"),
                );
                if i == 0 {
                    break;
                }
                it.prev().unwrap_or_else(|e| panic!("{ctx}: prev: {e}"));
                i -= 1;
            }
            if i > 0 {
                // A switch forward moves one key.
                it.next().unwrap_or_else(|e| panic!("{ctx}: next: {e}"));
                same(here(&it), want.get(i), &format!("{ctx}: next after prev"));
            }
        }
        // A forward position, then back across many key pages.
        let start = keys[rng.below(keys.len() as u64) as usize];
        let ctx = format!("{ctx}, seek {}", show(start));
        it.seek(start).unwrap_or_else(|e| panic!("{ctx}: {e}"));
        let mut i = want.partition_point(|(k, _)| k.as_slice() < start.as_slice());
        same(here(&it), want.get(i), &ctx);
        while i > 0 && here(&it).is_some() {
            it.prev().unwrap_or_else(|e| panic!("{ctx}: prev: {e}"));
            i -= 1;
            same(here(&it), Some(&want[i]), &format!("{ctx}: back to {i}"));
            if rng.chance(1, 2) {
                // Skip ahead: a fresh reverse seek further down.
                let j = rng.below(i as u64 + 1) as usize;
                it.seek_for_prev(&want[j].0)
                    .unwrap_or_else(|e| panic!("{ctx}: seek_for_prev: {e}"));
                i = j;
                same(here(&it), Some(&want[i]), &format!("{ctx}: skip to {i}"));
            }
        }
    }
}

fn case(seed: u64, shape: DiffShape, share: Share, cache: Cache) {
    let ctx = format!("seed {seed}, {share:?}, cache {cache:?}");
    let (m, shell, n) = diff_reference(seed, shape, cache);
    let limit = match share {
        Share::TwoX => m / 2,
        Share::ShellsOnly => n * shell + 64 * KIB,
        Share::BelowShells => n * shell / 2,
        other => panic!("test bug: {other:?}"),
    };
    let run = diff_build(seed, shape, options(Some(limit), cache));
    check(&run, seed, &format!("{ctx} (limit {limit} B)"));
}

#[test]
fn reverse_over_shells_matches_the_model_cache_off() {
    for_each_seed(
        "reverse_over_shells_matches_the_model_cache_off",
        1,
        |seed| {
            case(seed, DiffShape::plain(), Share::TwoX, Cache::Off);
        },
    );
}

#[test]
fn reverse_over_shells_matches_the_model_cache_cold() {
    for_each_seed(
        "reverse_over_shells_matches_the_model_cache_cold",
        1,
        |seed| {
            case(seed + 1, DiffShape::plain(), Share::TwoX, Cache::Cold);
        },
    );
}

#[test]
fn reverse_below_the_shells_matches_the_model_cache_warm() {
    for_each_seed(
        "reverse_below_the_shells_matches_the_model_cache_warm",
        1,
        |seed| {
            case(
                seed + 2,
                DiffShape::plain(),
                Share::BelowShells,
                Cache::Warm,
            );
        },
    );
}

/// 1 KiB keys: index pages hold few entries, so a table's index level 0
/// spans many pages and the reverse walk crosses back from one to the one
/// before (B4 mirrored).
#[test]
fn reverse_over_shells_with_long_keys_crosses_index_pages() {
    for_each_seed(
        "reverse_over_shells_with_long_keys_crosses_index_pages",
        2,
        |seed| {
            let cache = [Cache::Off, Cache::Cold][seed as usize % 2];
            case(seed + 3, DiffShape::long(), Share::ShellsOnly, cache);
        },
    );
}

/// Slice 050's forged index level 0 pages (the B4 cases: the page after a
/// chain's link out of order, or with `CONT_PREV` cleared), read in
/// reverse through shells: a full reverse walk is `Corruption`, never a
/// panic and never a clean end. Cache off and warm.
#[test]
fn a_forged_index_level0_page_is_corruption_in_reverse() {
    for c in forge::forged_successor() {
        for cache in [Cache::Off, Cache::Warm] {
            let ctx = format!("{}, cache {cache:?}", c.name);
            let fs = LogFs::over(Arc::new(c.store.fork()));
            let db = open(fs.arc(), options(Some(forge::PAGED_LIMIT), cache));
            for (no, p) in &c.patches {
                fs.patch(c.table.number, *no, p);
            }
            let r = catch_unwind(AssertUnwindSafe(|| -> gluon_storage::Result<usize> {
                let mut it = db.iter(IterOptions::default())?;
                it.seek_to_last()?;
                let mut n = 0;
                while it.valid() {
                    it.prev()?;
                    n += 1;
                }
                Ok(n)
            }));
            match r {
                Ok(Err(Error::Corruption(_))) => {}
                Ok(other) => panic!("{ctx}: a reverse walk gave {other:?}, want Corruption"),
                Err(p) => panic!("{ctx}: panicked: {}", panic_text(&*p)),
            }
            drop(db);
        }
    }
}
