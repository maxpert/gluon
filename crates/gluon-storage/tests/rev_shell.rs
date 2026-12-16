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
//! Review rulings (slice 048b, after review 1), each through `Db::iter`
//! over a store whose every table is a shell (`forge::PAGED_LIMIT`), the
//! bad pages patched in after open (`LogFs::patch`), the block cache cold
//! (64 pages) and warm (8 MiB, the walk run twice so the second meets
//! what the first cached), and off:
//!
//! - **Ruling 2, within one level 0 page:** a key page whose first entry
//!   is replaced by an earlier key of the group before it on the same
//!   level 0 page (the page rebuilt by the reference writer, restamped,
//!   resealed; it agrees with its own level 0 entry: separator, `run`,
//!   `front`). Only the reverse step's `order_across` against the level 0
//!   entry before it catches it.
//! - **Ruling 2, across level 0 pages:** a level 0 page that ends one
//!   group early (its last entry dropped, re-encoded), so the next level 0
//!   page's `aux` is not where it ends. Its first entry still follows the
//!   shortened page's last, so only crossing back's `aux` check catches
//!   it; without it the walk silently skips the dropped group.
//!
//!   Each walk starts with `seek_for_prev` just after the damage and steps
//!   back with `prev`, every pair checked against the fixture's model, and
//!   must end in `Corruption` within a bound, never a wrong pair, a clean
//!   end or a panic.
//! - **Ruling 4 (red):** a level 0 page that fails crossing back's checks
//!   (the `aux` case above, and one whose last entry is forged past the
//!   next page's first: `order_across`) is not admitted to the block
//!   cache: slice 050's `Fresh` contract, "a failed walk caches none of
//!   [the pages it read]". Observed as `forge::check_paged` does: the
//!   repeat walk (warm cache) reads that page from the file again.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rev_shell`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3d_util;
mod meta_util;

#[path = "meta_util/forge.rs"]
mod forge;

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use gluon_storage::table_cache::TableForm;
use gluon_storage::{Db, DbIter, Error, IterOptions};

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
    // Slice 058: a named share holds the staging slots on top.
    let limit = match share {
        Share::TwoX => cache.staging() + m / 2,
        Share::ShellsOnly => cache.staging() + n * shell + 64 * KIB,
        Share::BelowShells => cache.staging() + n * shell / 2,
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

// ---------------------------------------------------------------------------
// Review rulings 2 and 4: forged pages a reverse walk through a shell meets

/// The index of present key `k` in `s` (keys ascend with the index).
fn index_of(s: &Store, k: &[u8]) -> u64 {
    let (mut lo, mut hi) = (0, s.n);
    while lo < hi {
        let mid = (lo + hi) / 2;
        if s.key(mid).as_slice() < k {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    assert!(
        lo < s.n && s.key(lo) == k,
        "{}: test bug: {} is not a fixture key",
        s.name,
        show(k)
    );
    lo
}

/// A reverse walk on `db`: `seek_for_prev(from)`, then `prev` up to
/// `steps` times, each position checked against `s`'s model (the live
/// keys `<= from`, descending). `Ok(n)`: `Corruption` after `n` right
/// pairs. `Err`: a wrong pair, another error, or no `Corruption` within
/// the bound (or a clean end).
fn walk_back(db: &Db, s: &Store, from: &[u8], steps: usize) -> Result<usize, String> {
    let mut it = db
        .iter(IterOptions::default())
        .map_err(|e| format!("Db::iter: {e}"))?;
    let mut i = index_of(s, from) as i64;
    let mut r = it.seek_for_prev(from);
    let mut n = 0;
    loop {
        match r {
            Err(Error::Corruption(_)) => return Ok(n),
            Err(e) => return Err(format!("after {n} pairs: {e}, want Corruption")),
            Ok(()) => {}
        }
        while i >= 0 && s.deleted(i as u64) {
            i -= 1;
        }
        let want = (i >= 0).then(|| (s.key(i as u64), s.value(i as u64)));
        let got = here(&it);
        if got != want {
            return Err(format!(
                "pair {n}: at {:?}, want {:?}",
                got.as_ref().map(|p| show(&p.0)),
                want.as_ref().map(|p| show(&p.0))
            ));
        }
        if want.is_none() {
            return Err(format!("a clean end after {n} pairs, want Corruption"));
        }
        if n >= steps {
            return Err(format!("no Corruption within {n} pairs"));
        }
        i -= 1;
        n += 1;
        r = it.prev();
    }
}

/// A forged case and the key its walks start from.
struct Forged {
    case: forge::Case,
    /// The walk's `seek_for_prev` target: just after the damage.
    from: Vec<u8>,
    /// The level 0 page crossing back reads (rulings 2b and 4), if any.
    crossed: Option<u32>,
}

/// A table entry, owned: key, seq, kind, value.
type Owned = (Vec<u8>, u64, g3a_util::Kind, Vec<u8>);

/// Ruling 2 (a): in the long-key fixture (1 KiB keys: about three
/// entries per key page and per level 0 page), groups `a` and `b`
/// adjacent on one level 0 page (`b` not its first), both one key page.
/// Key page `b` is rebuilt with its first key replaced by `a`'s
/// second-to-last key (same length, so the layout, `front` and `run` are
/// unchanged; asserted against `b`'s level 0 entry), restamped and
/// resealed. The walk starts at `b`'s last key.
fn forged_order_within_level0_page() -> Forged {
    use g3a_util::{Model as RModel, kind_of, ref_table, topts_co};
    let s = long();
    let t = &s.tables[s.tables.len() / 2];
    let bytes = forge::read_file(&s.sim, t);
    let lv = forge::levels(t, &bytes);
    let fs: Arc<dyn gluon_storage::fs::Fs> = Arc::new(s.fork());
    let table = gluon_storage::table2::Table2::open(&fs, &t.path, t.pages, t.identity)
        .unwrap_or_else(|e| panic!("long: table {}: open: {e}", t.number));
    let geo = g3d_util::Geometry::of(&table);
    // Every entry, by group.
    let mut groups: Vec<Vec<Owned>> = vec![Vec::new(); geo.page.len()];
    {
        let mut it = table.iter();
        while let Some(e) = it.next().unwrap() {
            let g = geo.group_of(e.key, e.seq) as usize;
            groups[g].push((e.key.to_vec(), e.seq, kind_of(e.kind), e.value.to_vec()));
        }
    }
    // (level 0 page, entry i >= 1): groups a = ord - 1 and b = ord.
    let mut base = 0usize;
    let mut pick = None;
    for (j, (_, ip)) in lv[0].iter().enumerate() {
        let es = ip.entries();
        if j >= lv[0].len() / 2 {
            for i in 1..es.len() {
                let (a, b) = (base + i - 1, base + i);
                let plain = |g: usize| es[g - base].group.is_some_and(|(run, _)| run == 0);
                if plain(a)
                    && plain(b)
                    && groups[a].len() >= 2
                    && groups[b].len() >= 2
                    && groups[a].last().unwrap().0 != groups[b][0].0
                {
                    pick = Some((j, i, a, b));
                    break;
                }
            }
        }
        if pick.is_some() {
            break;
        }
        base += es.len();
    }
    let (j, i, a, b) = pick.expect("long: fixture: no two plain groups on one level 0 page");
    let sep = &lv[0][j].1.entries()[i];
    let (run, front) = sep.group.unwrap();
    let mut mb = RModel::default();
    for (n, (k, seq, kind, v)) in groups[b].iter().enumerate() {
        let key = if n == 0 {
            groups[a][groups[a].len() - 2].0.clone()
        } else {
            k.clone()
        };
        mb.put(&key, *seq, *kind, v);
    }
    let f = table.footer();
    let rt = ref_table(
        &mb,
        &topts_co(usize::from(f.inline_max), usize::from(f.old_inline_max)),
        t.identity,
        1,
    );
    assert_eq!(
        rt.region.refs.len(),
        1,
        "long: test bug: the forged group is not one key page"
    );
    let r0 = &rt.region.refs[0];
    assert_eq!(
        (r0.run, r0.front, &r0.last_key, r0.last_seq),
        (run, front, &sep.key, sep.seq),
        "long: test bug: the forged key page does not fit group {b}'s level 0 entry"
    );
    let bp = geo.page[b];
    let mut page = rt.pages[r0.page as usize];
    forge::put32(&mut page, 0xFF0, bp);
    forge::reseal(t, &mut page);
    let from = sep.key.clone();
    let case = forge::case(
        &format!(
            "key page {bp} (group {b}, level 0 page {}): first entry before group {a}'s last",
            lv[0][j].0
        ),
        s,
        t,
        None,
        None,
        |bytes| {
            forge::put_page(bytes, bp, &page);
            vec![bp]
        },
    );
    Forged {
        case,
        from,
        crossed: None,
    }
}

/// A level 0 page `j` of the small fixture's target table (not its last;
/// no `CONT_NEXT` into page `j + 1`; at least 3 entries), and the walk's
/// start: page `j + 1`'s first separator, so the walk crosses back from
/// `j + 1` into `j` after one group.
fn crossing(
    s: &'static Store,
) -> (
    &'static TableInfo,
    Vec<Vec<(u32, gluon_storage::page::index::IndexPage)>>,
    usize,
) {
    let (t, _) = forge::target(s);
    let bytes = forge::read_file(&s.sim, t);
    let lv = forge::levels(t, &bytes);
    let j = (0..lv[0].len() - 1)
        .find(|&j| {
            let (p, q) = (&lv[0][j].1, &lv[0][j + 1].1);
            p.entries().len() >= 3
                && p.flags() & forge::CONT_NEXT == 0
                && p.entries().last().unwrap().key != q.entries()[0].key
        })
        .expect("small: fixture: no level 0 page to cross back into");
    (t, lv, j)
}

/// Ruling 2 (b): level 0 page `j` ends one group early (its last entry
/// dropped, re-encoded; it parses on its own), so page `j + 1`'s `aux` is
/// not where page `j` ends. Page `j + 1`'s first entry still follows page
/// `j`'s new last entry (`order_across` holds), and every group page `j`
/// still names is where it says.
fn forged_aux() -> Forged {
    let s = small();
    let (t, lv, j) = crossing(s);
    let p = lv[0][j].0;
    let from = lv[0][j + 1].1.entries()[0].key.clone();
    let case = forge::case(
        &format!(
            "level 0 page {p} ends a group early: page {}'s aux is not where it ends",
            lv[0][j + 1].0
        ),
        s,
        t,
        None,
        None,
        |b| {
            forge::edit_path(t, b, p, |r| {
                r.entries.pop();
            });
            vec![p]
        },
    );
    Forged {
        case,
        from,
        crossed: Some(p),
    }
}

/// Ruling 4's second case: level 0 page `j`'s last entry forged past page
/// `j + 1`'s first (its key with a 0 byte appended; still the largest on
/// its page, so the page parses), so crossing back from `j + 1` fails
/// `order_across`.
fn forged_order_across_level0_pages() -> Forged {
    let s = small();
    let (t, lv, j) = crossing(s);
    let p = lv[0][j].0;
    let first = lv[0][j + 1].1.entries()[0].key.clone();
    let from = first.clone();
    let case = forge::case(
        &format!(
            "level 0 page {p}'s last entry past page {}'s first",
            lv[0][j + 1].0
        ),
        s,
        t,
        None,
        None,
        |b| {
            forge::edit_path(t, b, p, |r| {
                let mut k = first.clone();
                k.push(0);
                r.entries.last_mut().unwrap().key = k;
            });
            vec![p]
        },
    );
    Forged {
        case,
        from,
        crossed: Some(p),
    }
}

/// Opens a store over `c`'s fixture with every table a shell and the bad
/// pages patched in.
fn open_forged(c: &forge::Case, cache: Cache) -> (Db, LogFs) {
    let fs = LogFs::over(Arc::new(c.store.fork()));
    let db = open(fs.arc(), options(Some(forge::PAGED_LIMIT), cache));
    for (no, p) in &c.patches {
        fs.patch(c.table.number, *no, p);
    }
    (db, fs)
}

/// Ruling 2: the walk from just after the damage ends in `Corruption`
/// (never a wrong pair, a clean end or a panic), with the cache off, cold
/// and warm; warm, twice (the second walk meets what the first cached).
fn assert_reverse_corruption(f: &Forged) {
    for cache in [Cache::Off, Cache::Cold, Cache::Warm] {
        let ctx = format!("{}, cache {cache:?}", f.case.name);
        let (db, _fs) = open_forged(&f.case, cache);
        let walks = if cache == Cache::Warm { 2 } else { 1 };
        for w in 0..walks {
            let r = catch_unwind(AssertUnwindSafe(|| {
                walk_back(&db, f.case.store, &f.from, 400)
            }));
            match r {
                Ok(Ok(_)) => {}
                Ok(Err(e)) => panic!("{ctx}, walk {w}: {e}"),
                Err(p) => panic!("{ctx}, walk {w}: panicked: {}", panic_text(&*p)),
            }
        }
        drop(db);
    }
}

#[test]
fn a_key_page_out_of_order_within_its_level0_page_is_corruption_in_reverse() {
    assert_reverse_corruption(&forged_order_within_level0_page());
}

#[test]
fn a_level0_page_whose_successor_aux_disagrees_is_corruption_in_reverse() {
    assert_reverse_corruption(&forged_aux());
}

/// Ruling 4 (red): a level 0 page that fails crossing back's checks is not
/// cached. Warm cache: the first walk is `Corruption`; the repeat walk is
/// `Corruption` again and reads that page from the file again (a cached
/// copy would be a hit, with no read).
#[test]
fn a_level0_page_that_fails_crossing_back_is_not_cached() {
    let mut fails = Vec::new();
    for f in [forged_aux(), forged_order_across_level0_pages()] {
        let ctx = format!("{} (cache Warm)", f.case.name);
        let p = f.crossed.unwrap();
        let (db, fs) = open_forged(&f.case, Cache::Warm);
        let first = walk_back(&db, f.case.store, &f.from, 400);
        let m = fs.mark();
        let second = walk_back(&db, f.case.store, &f.from, 400);
        let reads = fs.since(m);
        if let Err(e) = first.and(second) {
            panic!("{ctx}: {e}");
        }
        let at = u64::from(p) * PS;
        let again = reads
            .iter()
            .any(|r| r.table == f.case.table.number && r.offset <= at && at < r.offset + r.len);
        if !again {
            fails.push(format!(
                "{ctx}: the repeat walk did not read level 0 page {p} from the file: the failed \
                 crossing cached it"
            ));
        }
        drop(db);
    }
    assert!(fails.is_empty(), "{}", fails.join("\n"));
}
