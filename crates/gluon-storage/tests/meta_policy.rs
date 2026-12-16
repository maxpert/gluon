//! Slice 050, acceptance 5: **the residency policy** (F1 to F5).
//!
//! - F1: a table loads Full only when its Full charge fits the share's
//!   free room without evicting anything; else as a shell.
//! - F2: a promotion never evicts (`named::promotion_never_evicts`).
//! - F5: read-only uniform gets at 2×: after warm-up, no promotion, no
//!   demotion and no table load.
//! - Flush and compaction churn: promotions ≤ demotions + tables
//!   registered (and, F5, each at most one per table registered).
//! - L0 tables are Full and pinned.
//! - F3: every unpinned Full table is demoted before any shell is evicted.
//! - F2: at most one promotion in flight. A held read (`LogFs::hold`)
//!   keeps a promotion's region read in flight; a get on another shell
//!   meanwhile reads paged and does not promote.
//!
//! Red on `main`: `Db::table_charges` and the hooks are stubs, and the
//! table cache reloads whole tables (F5's `opened` moves).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test meta_policy`.

mod meta_util;

use std::collections::BTreeSet;
use std::sync::Arc;

use gluon_storage::Db;
use gluon_storage::table_cache::TableForm;
use gluon_sys::StagingSlots;

use meta_util::named::{self, key_in, measured_gets, shells, unpinned_full};
use meta_util::*;

/// The table numbers in the store now.
fn numbers(fs: &LogFs) -> BTreeSet<u64> {
    tables(&*fs.arc()).iter().map(|t| t.number).collect()
}

/// Slice 058: the page cache's packed staging slots (`StagingSlots`,
/// `SLOTS` x `SLOT_BYTES`), charged to metadata at open, before the tables
/// load, while the cache has a frame arena (`block_cache_bytes > 0` and
/// `wire_frames`).
fn staging_charge(cache: Cache) -> u64 {
    if cache.bytes() > 0 && base_options().wire_frames {
        (StagingSlots::SLOTS * StagingSlots::SLOT_BYTES) as u64
    } else {
        0
    }
}

/// F1: the store opens at 2× (open loads every table, in key order).
/// Ruling (implementer's reserve rule accepted): a non-L0 table loads Full
/// only if its Full charge fits the free room with no eviction and room
/// left for every table not loaded yet to load as a shell. So:
///
/// - open makes no eviction, demotion or shell eviction;
/// - `live <= limit` after open;
/// - no table is a shell whose Full charge would have fit under `limit`
///   less the reserve for the tables still unloaded at its turn (each at
///   its shell charge).
#[test]
fn f1_full_only_when_it_fits_without_eviction() {
    let s = big();
    let (db, _fs) = s.open(Share::TwoX, Cache::Warm);
    let limit = s.limit(Share::TwoX, Cache::Warm).unwrap();
    let st = db.table_cache_stats();
    assert!(
        st.evicted == 0 && st.demotions == 0 && st.shell_evictions == 0,
        "loading at 2x evicted or demoted: {st:?}"
    );
    let u = db.memory_usage();
    assert!(
        u.metadata.live <= limit && u.metadata.live <= u.metadata.limit,
        "after open: live {} B above the limit {limit} B; {u:?}",
        u.metadata.live
    );
    let cs = charges(&db);
    let mut order: Vec<&TableInfo> = s.tables.iter().collect();
    order.sort_by(|a, b| a.smallest.cmp(&b.smallest));
    let n = order.len() as u64;
    // Slice 058: the staging slots are live before the first table loads.
    let mut live = staging_charge(Cache::Warm);
    let (mut full, mut shell) = (0, 0);
    let mut evidence = Vec::new();
    for (k, t) in order.into_iter().enumerate() {
        let c = cs
            .get(&t.number)
            .unwrap_or_else(|| panic!("table {} not loaded", t.number));
        let after = n - k as u64 - 1;
        match c.form {
            TableForm::Full => full += 1,
            TableForm::Shell => {
                shell += 1;
                let reserve = after * c.charge;
                evidence.push(format!(
                    "table {} (#{k}): shell, Full {} B, {live} B live, reserve {reserve} B \
                     ({after} unloaded x {} B), limit {limit} B",
                    t.number, c.wanted, c.charge
                ));
                assert!(
                    live + c.wanted + reserve > limit,
                    "table {}: a shell, but its Full charge {} B fit ({live} B live, reserve \
                     {reserve} B for {after} unloaded tables, limit {limit} B)\n{}",
                    t.number,
                    c.wanted,
                    evidence.join("\n")
                );
            }
        }
        live += c.charge;
    }
    eprintln!(
        "F1 at 2x: {full} Full, {shell} shells\n{}",
        evidence.join("\n")
    );
    assert!(full > 0 && shell > 0, "2x: {full} Full, {shell} shells");
    assert_eq!(st.full, full);
    assert_eq!(st.shells, shell);
}

#[test]
fn a_promotion_never_evicts() {
    named::promotion_never_evicts();
}

/// F5: read-only uniform gets at 2× after warm-up: no promotion, no
/// demotion, no load of either form.
#[test]
fn read_only_steady_state_moves_nothing() {
    let s = big();
    let (db, fs) = s.open(Share::TwoX, Cache::Warm);
    fs.set_logging(false);
    warm_up(s, &db, measured_gets(), "warm-up");
    let a = db.table_cache_stats();
    for i in uniform(s, 0xF5, measured_gets()) {
        get_ok(s, &db, i, "steady");
    }
    let d = delta(&a, &db.table_cache_stats());
    assert!(
        d.promotions == 0
            && d.demotions == 0
            && d.opened == 0
            && d.full_loads == 0
            && d.shell_loads == 0
            && d.shell_evictions == 0,
        "read-only steady state after warm-up: {d:?}"
    );
}

/// Flush and compaction churn at 2× (`Inline`): overwrites of the fixture's
/// keys, so compactions rewrite its tables. Promotions ≤ demotions +
/// tables registered; and, F5, demotions and promotions each at most one
/// per table registered. Tables registered are bounded by the new table
/// numbers (the newest table always survives a compaction).
#[test]
fn churn_promotions_are_bounded_by_installs() {
    let s = big();
    let (db, fs) = s.open_with(Share::TwoX, Cache::Warm, |o| o.memtable_bytes = 1 << 20);
    fs.set_logging(false);
    warm_up(s, &db, measured_gets() / 4, "warm-up");
    let before = numbers(&fs);
    let top = *before.iter().max().unwrap();
    let a = db.table_cache_stats();
    let mut rng = Rng::new(77);
    for round in 0..8 {
        let mut b = gluon_storage::WriteBatch::new();
        for _ in 0..4_000 {
            let i = rng.below(s.n);
            b.put(&s.key(i), &s.value(i));
        }
        db.write(&b, false).unwrap();
        for i in uniform(s, round, 2_000) {
            get_ok(s, &db, i, &format!("round {round}"));
        }
    }
    db.flush().unwrap();
    db.compact().unwrap();
    let d = delta(&a, &db.table_cache_stats());
    assert!(
        d.shell_loads > 0,
        "fixture: no table was read as a shell; {d:?}"
    );
    let after = numbers(&fs);
    let registered = after.iter().max().unwrap().saturating_sub(top);
    assert!(registered > 0, "fixture: no table was registered");
    assert!(
        d.promotions <= d.demotions + registered,
        "{} promotions > {} demotions + {registered} tables registered; {d:?}",
        d.promotions,
        d.demotions
    );
    assert!(
        d.demotions <= registered && d.promotions <= registered,
        "F5: more than one demotion or promotion per table registered ({registered}); {d:?}"
    );
}

/// L0 tables are Full and pinned.
#[test]
fn l0_tables_are_full_and_pinned() {
    let s = big();
    let (db, fs) = s.open(Share::TwoX, Cache::Warm);
    db.check_table_cache().unwrap();
    let before = numbers(&fs);
    let mut b = gluon_storage::WriteBatch::new();
    for j in 0..5_000u64 {
        let k = format!("w{j:015}").into_bytes();
        b.put(&k, &value(&k, 2, 100));
    }
    db.write(&b, false).unwrap();
    db.flush().unwrap();
    assert!(db.shape().tables[0] > 0, "fixture: no L0 table");
    let cs = charges(&db);
    let new: Vec<u64> = numbers(&fs).difference(&before).copied().collect();
    assert!(!new.is_empty());
    for n in new {
        let c = cs
            .get(&n)
            .unwrap_or_else(|| panic!("L0 table {n} not loaded"));
        assert!(
            c.form == TableForm::Full && c.pinned,
            "L0 table {n}: {c:?}, want Full and pinned"
        );
    }
}

/// F3: as L0 tables (Full, pinned) fill the share, unpinned Full tables
/// are demoted first; a shell is evicted only once no unpinned Full table
/// is left.
#[test]
fn full_tables_are_demoted_before_any_shell_is_evicted() {
    let s = big();
    let (db, fs) = s.open_with(Share::TwoX, Cache::Warm, |o| {
        o.memtable_bytes = 2 << 20;
        o.l0_compaction_trigger = 1000;
        o.l0_stop_trigger = 1000;
    });
    fs.set_logging(false);
    db.check_table_cache().unwrap();
    let mut evicted_at = None;
    for round in 0..40u64 {
        let a = db.table_cache_stats();
        let mut b = gluon_storage::WriteBatch::new();
        for j in 0..15_000u64 {
            let k = format!("w{round:03}{j:012}").into_bytes();
            b.put(&k, &value(&k, 3, 100));
        }
        db.write(&b, false).unwrap();
        db.flush().unwrap();
        let st = db.table_cache_stats();
        if st.shell_evictions > a.shell_evictions {
            let left = unpinned_full(&db);
            assert!(
                left.is_empty(),
                "round {round}: a shell was evicted while Full tables {left:?} were not demoted; \
                 {st:?}"
            );
            evicted_at.get_or_insert(round);
        }
    }
    let st = db.table_cache_stats();
    assert!(
        evicted_at.is_some() && st.demotions > 0,
        "fixture: no shell was evicted after 40 flushes; {st:?}"
    );
}

/// F2: one promotion in flight. Three demotions make room; a get on shell
/// B starts a promotion whose region read is held; meanwhile a get on
/// shell C reads paged (no region read), C stays a shell, and the
/// promotion hook on C declines. Released, B is Full: one promotion.
#[test]
fn at_most_one_promotion_in_flight() {
    let s = big();
    let (db, fs) = s.open(Share::TwoX, Cache::Warm);
    db.check_table_cache().unwrap();
    for &n in &unpinned_full(&db)[..3] {
        assert!(db.demote_table(n).unwrap(), "demote {n}");
    }
    let sh = shells(&db);
    assert!(sh.len() >= 2);
    let (b, c) = (sh[0], sh[sh.len() / 2]);
    let tb = s.tables.iter().find(|t| t.number == b).unwrap().clone();
    fs.hold(move |r| r.table == b && tb.is_region(r));
    let _release = fs.releaser();
    let a = db.table_cache_stats();
    let db = Arc::new(db);
    let reader = {
        let db = Arc::clone(&db);
        let p = Planted::here();
        std::thread::spawn(move || {
            p.plant();
            let s = big();
            get_ok(s, &db, key_in(s, b), "the promoting get");
        })
    };
    let held = fs.wait_held();
    assert_eq!(held.table, b);
    let m = fs.mark();
    get_ok(s, &db, key_in(s, c), "the get on C during the promotion");
    let reads = fs.since(m);
    let cl = classify(&s.tables, &reads);
    assert_eq!(
        cl.regions, 0,
        "C was read whole while B's promotion was in flight"
    );
    assert!(!db.promote_table(c).unwrap(), "a second promotion started");
    assert!(shells(&db).contains(&c), "C is not a shell");
    fs.release();
    reader.join().unwrap();
    let d = delta(&a, &db.table_cache_stats());
    assert_eq!(d.promotions, 1, "{d:?}");
    let cs = charges(&db);
    assert_eq!(cs[&b].form, TableForm::Full, "B after its promotion");
    let db: Db = Arc::try_unwrap(db).ok().unwrap();
    db.close().unwrap();
}

/// Ruling 11: a scan on shells walks their index pages and promotes
/// nothing, even with room for a promotion.
#[test]
fn a_scan_never_promotes() {
    let s = big();
    let (db, fs) = s.open(Share::TwoX, Cache::Warm);
    db.check_table_cache().unwrap();
    for &n in &unpinned_full(&db)[..3] {
        assert!(db.demote_table(n).unwrap(), "demote {n}");
    }
    let sh = shells(&db);
    let a = db.table_cache_stats();
    let m = fs.mark();
    for &n in &sh {
        let i = key_in(s, n);
        let got = db.scan(&s.key(i), None, 2_000).unwrap();
        assert_eq!(
            got.len(),
            2_000.min((s.n - i) as usize),
            "scan in shell {n}"
        );
        assert_eq!(got[0], (s.key(i), s.value(i)));
    }
    let d = delta(&a, &db.table_cache_stats());
    let cl = classify(&s.tables, &fs.since(m));
    assert_eq!(d.promotions, 0, "a scan promoted: {d:?}");
    assert_eq!(cl.regions, 0, "a scan read a region: {cl:?}");
    assert_eq!(shells(&db), sh, "the shells changed under scans");
}

/// Ruling (slice 050 bug): `Db::open` takes the adaptive I/O controller's
/// metadata charge (`CONTROL_CHARGE`, 4,096 B) before the tables load, so
/// F1 and the evictions at open account for it and an idle store is never
/// `over` after open. `adaptive_io` on; the share the staging slots (slice
/// 058, charged at open too) plus an exact multiple of the shell charge
/// (half the tables' shells), so every table loads as a shell and the
/// staging slots and the shells alone would fill the share exactly.
#[test]
fn open_charges_the_io_controller_before_the_tables() {
    let s = big();
    let shell = shell_charge(s);
    let n = s.tables.len() as u64;
    // Slice 058: the staging slots are charged at open too, before the
    // tables; the share holds them on top of the shells.
    let staging = staging_charge(Cache::Warm);
    let limit = staging + shell * (n / 2);
    let control = gluon_storage::fs::control::CONTROL_CHARGE as u64;
    assert!(
        control < shell,
        "fixture: the controller's charge {control} B >= a shell's {shell} B"
    );
    let (db, _fs) = s.open_with(Share::Bytes(limit), Cache::Warm, |o| o.adaptive_io = true);
    let u = db.memory_usage();
    let st = db.table_cache_stats();
    let ctx = format!(
        "{n} tables, shell {shell} B, limit {limit} B, controller {control} B, staging \
         {staging} B; {u:?}; {st:?}"
    );
    assert_eq!(u.metadata.limit, limit, "{ctx}");
    assert!(
        u.metadata.live <= limit && !u.over,
        "after open: metadata live {} B over the limit {limit} B (over {}): {ctx}",
        u.metadata.live,
        u.over
    );
    assert_eq!(st.demotions, 0, "{ctx}");
    assert_eq!(st.full, 0, "a table loaded Full: {ctx}");
    // F1 needs room for the controller (and the staging slots) and as many
    // shells as fit after them.
    // A shell eviction counts in `evicted` too (`shell_evictions` is a
    // subset), so `evicted` alone is every eviction.
    let fit = (limit - control - staging) / shell;
    assert!(
        st.evicted <= n - fit,
        "open evicted more than F1 needs ({} of {n}, {fit} fit): {ctx}",
        st.evicted
    );
    db.close().unwrap();
}
