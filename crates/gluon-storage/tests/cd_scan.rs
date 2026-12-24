//! Scans and iterators decode the packed values they visit, from the pages they read or find in the
//! cache, into a buffer the iterator owns. The fixtures are `tests/cc_util`'s packed store and
//! `tests/cd_util`'s twins and several-table store (read both module docs).
//!
//! - **Differential:** forward and reverse full scans, seeks (`seek`,
//!   `seek_for_prev`) with a seeded number of steps, direction switches,
//!   bounded iterators and `Db::scan` answer what the raw twin answers and
//!   the model holds; L0 and L1, runs and ILV, with a dictionary and
//!   without; seeded cache erasures between operations.
//! - **Decodes:** a full scan, forward or reverse, decodes each packed
//!   value once (the decode counter); a partial scan decodes the packed
//!   values it returns and at most one more per source (the merge's head).
//! - **A key-only scan** (`IterOptions::keys_only`) decodes nothing; its pages per scan are
//!   reported (key pages carry inline values too).
//! - **A merging scan over tables with different dictionaries** (slot 1
//!   under two dictionaries, and slot 0) reads the model; with as many
//!   pool contexts as sources it rebinds at most once per source (one
//!   bound context per source); with one context it still reads the
//!   model; rebinds are reported.
//! - **The iterator's value buffer is reader-held:** positioned on the
//!   65,536 B packed value, the iterator charges the metadata share at
//!   least its 65,536 decoded bytes, and no less than the stored twin's
//!   iterator charges for the same position.
//! - **Corruption:** a scan that reaches a packed value that fails its
//!   decode is `Err(Corruption)`, never a panic; a scan that starts past
//!   it reads the model.
//! - **`Db::scan` over a mix** of raw, packed and large values and tombstones, under newer
//!   versions, now and at a snapshot, reads the models and decodes only what it returns. On a
//!   damaged packed value it gives the iterator's error, and only when it gets there.
//!
//! Seeds: `GLUON_CC_SEEDS` (default 2), `GLUON_CC_SEED=n` replays one.
//! Every failure names its spec and seed.
//!
//! Run: `cargo test -p gluon-storage --release --test cd_scan`.

mod audit_util;
mod cc_util;
mod cd_util;
mod verify_util;

use gluon_storage::db::ValueLayout;
use gluon_storage::fs::SimRng;
use gluon_storage::page::PAGE_SIZE;
use gluon_storage::{Db, Error, IterOptions};

use cc_util::*;
use cd_util::*;

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

// ───────────────────────────── helpers ─────────────────────────────

/// Runs `f` against `db`, turning a panic into a failure that names `what`
/// and an `Err` into one too.
#[track_caller]
fn ok<T>(what: &str, f: impl FnOnce() -> gluon_storage::Result<T>) -> T {
    match no_panic(f) {
        Err(p) => panic!("{what}: panicked: {p}"),
        Ok(Err(e)) => panic!("{what}: {e}"),
        Ok(Ok(v)) => v,
    }
}

fn rev_all(db: &Db) -> gluon_storage::Result<Pairs> {
    let mut it = db.iter(IterOptions::default())?;
    it.seek_to_last()?;
    let mut out = Vec::new();
    while it.valid() {
        out.push(pair(&mut it, true)?);
        it.prev()?;
    }
    Ok(out)
}

/// `seek(k)` then up to `n` entries forward, then (`back`) `n` steps back.
fn seek_walk(db: &Db, k: &[u8], n: usize, back: bool) -> gluon_storage::Result<Pairs> {
    let mut it = db.iter(IterOptions::default())?;
    it.seek(k)?;
    let mut out = Vec::new();
    for _ in 0..n {
        if !it.valid() {
            break;
        }
        out.push(pair(&mut it, false)?);
        it.next()?;
    }
    if back {
        for _ in 0..n {
            it.prev()?;
            if !it.valid() {
                break;
            }
            out.push(pair(&mut it, true)?);
        }
    }
    Ok(out)
}

/// `seek_for_prev(k)` then up to `n` entries back.
fn seek_back(db: &Db, k: &[u8], n: usize) -> gluon_storage::Result<Pairs> {
    let mut it = db.iter(IterOptions::default())?;
    it.seek_for_prev(k)?;
    let mut out = Vec::new();
    for _ in 0..n {
        if !it.valid() {
            break;
        }
        out.push(pair(&mut it, true)?);
        it.prev()?;
    }
    Ok(out)
}

/// A forward scan of `[lo, hi)`.
fn bounded(db: &Db, lo: &[u8], hi: &[u8]) -> gluon_storage::Result<Pairs> {
    let mut it = db.iter(IterOptions::default().lower_bound(lo).upper_bound(hi))?;
    it.seek_to_first()?;
    let mut out = Vec::new();
    while it.valid() {
        out.push(pair(&mut it, false)?);
        it.next()?;
    }
    Ok(out)
}

#[track_caller]
fn same(what: &str, got: &Pairs, want: &Pairs) {
    assert_eq!(got.len(), want.len(), "{what}: entries");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g == w,
            "{what}: entry {i}: {} ({} B), want {} ({} B)",
            show(&g.0),
            g.1.len(),
            show(&w.0),
            w.1.len()
        );
    }
}

fn is_packed_key(fx: &Fixture, k: &[u8]) -> bool {
    fx.ents.iter().any(|e| e.key == k && e.is_packed())
}

// ───────────────────────────── differential ─────────────────────────────

/// Differential scans (forward, reverse, seek) against an uncompressed store.
#[test]
fn scans_match_the_uncompressed_store() {
    for spec in all_specs() {
        let (fx, raw) = with_twin(&spec, Twin::Raw);
        let what = fx.what();
        let db = fx.open_ok();
        let rdb = raw.open_ok();
        let model = live(&fx.model);
        let fwd = ok(&format!("{what}: forward scan"), || scan_all(&db));
        same(
            &format!("{what}: forward scan against the raw twin"),
            &fwd,
            &ok("raw twin", || scan_all(&rdb)),
        );
        same(
            &format!("{what}: forward scan against the model"),
            &fwd,
            &model,
        );
        let mut back = model.clone();
        back.reverse();
        cold(&db, &fx);
        same(
            &format!("{what}: reverse scan"),
            &ok(&format!("{what}: reverse scan"), || rev_all(&db)),
            &back,
        );
        same(
            &format!("{what}: Db::scan"),
            &ok(&format!("{what}: Db::scan"), || {
                db.scan(b"", None, usize::MAX)
            }),
            &model,
        );
        let mut keys: Vec<Vec<u8>> = fx.model.keys().cloned().collect();
        keys.extend(absent_keys());
        for seed in seeds(2) {
            let mut r = SimRng::new(seed ^ 0xCD_5CA7);
            for op in 0..24 {
                let what = format!("{what}, seed {seed}, op {op}");
                if r.below(3) == 0 {
                    cold(&db, &fx);
                }
                let k = keys[r.below(keys.len() as u64) as usize].clone();
                let n = 1 + r.below(40) as usize;
                match r.below(4) {
                    0 => {
                        let back = r.below(2) == 1;
                        let w = format!("{what}: seek {} then {n} next (back {back})", show(&k));
                        same(
                            &w,
                            &ok(&w, || seek_walk(&db, &k, n, back)),
                            &ok("raw twin", || seek_walk(&rdb, &k, n, back)),
                        );
                    }
                    1 => {
                        let w = format!("{what}: seek_for_prev {} then {n} prev", show(&k));
                        same(
                            &w,
                            &ok(&w, || seek_back(&db, &k, n)),
                            &ok("raw twin", || seek_back(&rdb, &k, n)),
                        );
                    }
                    2 => {
                        let k2 = keys[r.below(keys.len() as u64) as usize].clone();
                        let (lo, hi) = if k < k2 { (k, k2) } else { (k2, k) };
                        if lo == hi {
                            continue;
                        }
                        let w = format!("{what}: [{}, {})", show(&lo), show(&hi));
                        same(
                            &w,
                            &ok(&w, || bounded(&db, &lo, &hi)),
                            &ok("raw twin", || bounded(&rdb, &lo, &hi)),
                        );
                    }
                    _ => {
                        let w = format!("{what}: Db::scan from {} limit {n}", show(&k));
                        same(
                            &w,
                            &ok(&w, || db.scan(&k, None, n)),
                            &ok("raw twin", || rdb.scan(&k, None, n)),
                        );
                    }
                }
            }
        }
        db.close().expect("close");
        rdb.close().expect("close");
    }
}

// ───────────────────────────── decodes ─────────────────────────────

/// A full scan, forward or reverse, cold or warm, decodes each packed value exactly once; a scan of
/// n entries from a seek decodes the packed values among them and at most one more per source.
#[test]
fn a_scan_decodes_each_packed_value_it_visits_once() {
    for spec in [
        Spec::new(Shape::L1, ValueLayout::Runs, true),
        Spec::new(Shape::L0, ilv4(), false),
        Spec::new(Shape::L1, ilv4(), true),
    ] {
        let fx = packed_store(&spec);
        let what = fx.what();
        let db = fx.open_ok();
        let n_packed = fx.packed().len() as u64;
        for pass in ["cold", "warm"] {
            if pass == "cold" {
                cold(&db, &fx);
            }
            let d0 = decodes(&db);
            ok(&what, || scan_all(&db));
            assert_eq!(
                decodes(&db) - d0,
                n_packed,
                "{what}: a {pass} forward scan decodes each packed value once"
            );
            if pass == "cold" {
                cold(&db, &fx);
            }
            let d0 = decodes(&db);
            ok(&what, || rev_all(&db));
            assert_eq!(
                decodes(&db) - d0,
                n_packed,
                "{what}: a {pass} reverse scan decodes each packed value once"
            );
        }
        let sources = 1 + u64::from(fx.other.is_some());
        let keys: Vec<Vec<u8>> = fx.model.keys().cloned().collect();
        for seed in seeds(2) {
            let mut r = SimRng::new(seed ^ 0xCD_DEC0);
            for _ in 0..8 {
                let k = keys[r.below(keys.len() as u64) as usize].clone();
                let n = 1 + r.below(30) as usize;
                let d0 = decodes(&db);
                let got = ok(&what, || seek_walk(&db, &k, n, false));
                let d = decodes(&db) - d0;
                let visited = got.iter().filter(|(k, _)| is_packed_key(&fx, k)).count() as u64;
                assert!(
                    (visited..=visited + sources).contains(&d),
                    "{what}, seed {seed}: seek {} and {n} entries: {d} decodes for {visited} packed values \
                     returned ({sources} sources)",
                    show(&k)
                );
            }
        }
        db.close().expect("close");
    }
}

/// A key-only scan (`IterOptions::keys_only`) decodes nothing, forward and reverse, cold: the live
/// keys come in order. It also prints the pages read per scan.
#[test]
fn a_key_only_scan_decodes_nothing() {
    for spec in all_specs() {
        let fx = packed_store(&spec);
        let what = fx.what();
        let (db, log) = open_logged(&fx, read_opts(&fx, |_| {}));
        let want: Vec<Vec<u8>> = live(&fx.model).into_iter().map(|p| p.0).collect();
        cold(&db, &fx);
        log.clear();
        let d0 = decodes(&db);
        let got = ok(&format!("{what}: key-only forward scan"), || {
            let mut it = db.iter(IterOptions::default().keys_only())?;
            it.seek_to_first()?;
            let mut out = Vec::new();
            while it.valid() {
                out.push(it.key().unwrap().to_vec());
                it.next()?;
            }
            Ok(out)
        });
        assert_eq!(
            decodes(&db) - d0,
            0,
            "{what}: a key-only forward scan decodes nothing"
        );
        assert!(got == want, "{what}: the key-only scan's keys");
        let pages: u64 = group_reads(&fx.table, &log.take())
            .iter()
            .map(|r| u64::from(r.1))
            .sum();
        println!(
            "cd_scan report: {what}: key-only forward scan, cold: {pages} group pages read of {} \
             ({} key pages)",
            fx.table.footer.group_pages, fx.table.footer.key_pages
        );
        cold(&db, &fx);
        let d0 = decodes(&db);
        let got = ok(&format!("{what}: key-only reverse scan"), || {
            let mut it = db.iter(IterOptions::default().keys_only())?;
            it.seek_to_last()?;
            let mut out = Vec::new();
            while it.valid() {
                out.push(it.key().unwrap().to_vec());
                it.prev()?;
            }
            Ok(out)
        });
        assert_eq!(
            decodes(&db) - d0,
            0,
            "{what}: a key-only reverse scan decodes nothing"
        );
        let mut back = want.clone();
        back.reverse();
        assert!(got == back, "{what}: the key-only reverse scan's keys");
        db.close().expect("close");
    }
}

// ───────────────────────────── several dictionaries ─────────────────────────────

/// Three tables: key i (0..120) in table i mod 3, under dictionaries a and
/// b (20,000 B each, distinct) and none.
fn merging_tables() -> Vec<TableSpec> {
    (0..3u64)
        .map(|t| {
            let ents = (0..120u64)
                .filter(|i| i % 3 == t)
                .map(|i| (key(i), value(i)))
                .collect();
            let dict = (t < 2).then(|| dict_of(20_000, t));
            (ents, dict)
        })
        .collect()
}

/// The merging fixture holds what the test assumes, with no packed read: three tables, each with a
/// packed value, two with a dictionary (distinct ids), one without; runs and ILV.
#[test]
fn merging_fixture_holds_three_dictionaries() {
    for layout in [ValueLayout::Runs, ilv4()] {
        let m = several_tables(layout, &merging_tables(), Twin::Packed, "merging fixture");
        let ids: Vec<Option<u64>> = m
            .tables
            .iter()
            .map(|t| t.footer.codec.dicts.first().map(|d| d.dict_id))
            .collect();
        assert!(
            ids[0].is_some() && ids[1].is_some() && ids[0] != ids[1] && ids[2].is_none(),
            "{layout:?}: fixture: dictionary ids {ids:?}"
        );
        several_tables(
            layout,
            &merging_tables(),
            Twin::Raw,
            "merging fixture (raw)",
        );
    }
}

/// A merging scan over several tables with different dictionaries: three L0 tables holding
/// interleaved keys (key i in table i mod 3), under two different dictionaries (slot 1 each) and
/// none (slot 0). Forward and reverse scans read the model and the raw twin; each packed value
/// decodes once; with the default pool (4 contexts, at least one per source) a scan rebinds at most
/// once per source; with one context it still reads the model (rebinds are printed, not bounded).
#[test]
fn merging_scan_over_tables_with_different_dictionaries() {
    for layout in [ValueLayout::Runs, ilv4()] {
        let tables = merging_tables();
        let what = format!("three L0 tables, {layout:?}, dictionaries a, b and none");
        let m = several_tables(layout, &tables, Twin::Packed, &what);
        let raw = several_tables(layout, &tables, Twin::Raw, &format!("{what} (raw twin)"));
        let want = live(&m.model);
        let sources = m.tables.len() as u64;
        for n in [4u8, 1] {
            let mut o = m.opts.clone();
            o.compression.decoder_contexts = n;
            let db = m.open(o);
            let rdb = raw.open(raw.opts.clone());
            let what = format!("{what}, {n} decoder contexts");
            let s0 = db.decoder_pool_stats();
            let fwd = ok(&format!("{what}: forward"), || scan_all(&db));
            let s1 = db.decoder_pool_stats();
            same(&format!("{what}: forward against the model"), &fwd, &want);
            same(
                &format!("{what}: forward against the raw twin"),
                &fwd,
                &ok("raw twin", || scan_all(&rdb)),
            );
            assert_eq!(
                s1.decodes - s0.decodes,
                m.packed() as u64,
                "{what}: one decode per packed value"
            );
            println!(
                "cd_scan report: {what}: forward scan of {} entries ({} packed): {} rebinds, {} checkouts",
                fwd.len(),
                m.packed(),
                s1.rebinds - s0.rebinds,
                s1.checkouts - s0.checkouts
            );
            if usize::from(n) >= m.tables.len() {
                assert!(
                    s1.rebinds - s0.rebinds <= sources,
                    "{what}: a merging scan binds one context per source: {} rebinds over {sources} sources",
                    s1.rebinds - s0.rebinds
                );
            }
            let mut back = want.clone();
            back.reverse();
            let s2 = db.decoder_pool_stats();
            same(
                &format!("{what}: reverse"),
                &ok(&format!("{what}: reverse"), || rev_all(&db)),
                &back,
            );
            let s3 = db.decoder_pool_stats();
            if usize::from(n) >= m.tables.len() {
                assert!(
                    s3.rebinds - s2.rebinds <= sources,
                    "{what}: reverse: {} rebinds over {sources} sources",
                    s3.rebinds - s2.rebinds
                );
            }
            db.close().expect("close");
            rdb.close().expect("close");
        }
    }
}

// ───────────────────────────── reader-held ─────────────────────────────

/// The iterator's value buffer is charged as reader-held bytes: positioned (by `seek`) on the
/// 65,536 B packed value, the iterator's charge to the metadata share is at least 65,536 B and no
/// less than the stored twin's iterator at the same key (which holds the 65,535 stored bytes as a
/// raw value).
#[test]
fn iterator_value_buffer_is_charged_as_reader_held() {
    for layout in [ValueLayout::Runs, ilv4()] {
        let spec = edge_spec(Spec::new(Shape::L1, layout, true));
        let (fx, tw) = with_twin(&spec, Twin::Stored);
        let what = fx.what();
        let big = key(EDGE_MAX);
        // Both stores are warmed with the same key, so their cache states
        // match and the comparison measures the value buffer alone: the
        // dictionary loaded (charged to the table) before the base.
        let warm = fx
            .packed_keys()
            .first()
            .cloned()
            .unwrap_or_else(|| fx.raw_keys()[0].clone());
        let charge = |f: &Fixture| -> u64 {
            let db = f.open_ok();
            ok(&what, || db.get(&warm));
            let base = db.memory_usage().metadata.live;
            let mut it = db.iter(IterOptions::default()).expect("iter");
            it.seek(&big)
                .unwrap_or_else(|e| panic!("{}: seek: {e}", f.what()));
            assert_eq!(it.key(), Some(&big[..]), "{}: positioned", f.what());
            let want = f.model[&big].as_ref().unwrap();
            assert!(
                it.value() == Some(&want[..]),
                "{}: the value at the big key",
                f.what()
            );
            let held = db.memory_usage().metadata.live.saturating_sub(base);
            drop(it);
            db.close().expect("close");
            held
        };
        let (p, t) = (charge(&fx), charge(&tw));
        assert!(
            p >= 65_536 && p >= t,
            "{what}: the iterator positioned on the 65,536 B packed value charges {p} B \
             (the stored twin's: {t} B)"
        );
    }
}

// ───────────────────────────── corruption ─────────────────────────────

/// A scan that reaches a packed value that fails its decode (F7, F9) is
/// `Err(Corruption)`, never a panic, forward and reverse; a scan that
/// starts past it reads the model.
#[test]
fn a_bad_packed_value_fails_the_scan_that_reaches_it() {
    for layout in [ValueLayout::Runs, ilv4()] {
        let base = packed_store(&Spec::new(Shape::L1, layout, true));
        for (i, p) in [
            (base.first_kind2(), Plant::LenPlusOne),
            (base.first_kind5(), Plant::NoOps),
        ] {
            let fx = packed_store(&Spec::new(Shape::L1, layout, true).plant(i, p));
            let bad = fx.nth_packed(i).key.clone();
            let what = format!("{}: entry {i} ({})", fx.what(), show(&bad));
            let db = fx.open_ok();
            for (dir, r) in [
                ("forward", no_panic(|| scan_all(&db))),
                ("reverse", no_panic(|| rev_all(&db))),
                ("Db::scan", no_panic(|| db.scan(b"", None, usize::MAX))),
            ] {
                match r {
                    Err(p) => panic!("{what}: {dir} scan panicked: {p}"),
                    Ok(Err(Error::Corruption(_))) => {}
                    Ok(other) => panic!(
                        "{what}: {dir} scan: want Corruption, got {:?}",
                        other.map(|v| v.len())
                    ),
                }
            }
            let mut past = bad.clone();
            past.push(0);
            let tail: Pairs = live(&fx.model)
                .into_iter()
                .filter(|(k, _)| *k > bad)
                .collect();
            let w = format!("{what}: a scan from past it");
            same(&w, &ok(&w, || db.scan(&past, None, usize::MAX)), &tail);
            db.close().expect("close");
        }
    }
}

// ───────────────────────────── Db::scan ─────────────────────────────

/// `Db::scan` over raw, packed (with and without a dictionary) and large values and tombstones,
/// with a newer table and a memtable over them: the newest view, and the view of a snapshot taken
/// before, whole, bounded and limited. A scan decodes the packed values it returns, each once, and
/// no hidden one.
#[test]
fn db_scan_reads_mixed_values_and_a_snapshot() {
    for spec in all_specs() {
        let fx = packed_store(&spec);
        let what = fx.what();
        assert!(
            fx.model[&key(LARGE_AT)].as_ref().unwrap().len() > 65_536
                && (spec.shape == Shape::L1 || !fx.tomb_keys().is_empty()),
            "{what}: fixture: a large value, and tombstones in L0"
        );
        let db = fx.open_ok();
        let snap = db.snapshot();
        let old = fx.model.clone();
        let mut new = old.clone();
        let mut r = SimRng::new(0xCD_5CA8);
        for i in 0..KEYS {
            let v = match i % 7 {
                0 => None,
                1 => Some(text(&mut r, 30)),
                2 => Some(text(&mut r, 3_000)),
                3 if i % 5 == 0 => Some(noise(&mut r, LARGE_LEN + i as usize)),
                _ => continue,
            };
            match &v {
                Some(v) => db.put(&key(i), v).expect("put"),
                None => db.delete(&key(i)).expect("delete"),
            };
            new.insert(key(i), v);
            // The first half in a table, the rest in the memtable.
            if i == KEYS / 2 {
                db.flush().expect("flush");
            }
        }
        for (view, model) in [("now", &new), ("snapshot", &old)] {
            let all = live(model);
            let n = all.len();
            let at_big = all.iter().position(|p| p.1.len() > 65_536).unwrap();
            for (from, to, limit) in [
                (0, n, usize::MAX),
                (0, n, n / 2),
                (at_big, n, 1),
                (n / 3, 2 * n / 3, usize::MAX),
                (n / 3, 2 * n / 3, 5),
            ] {
                let w = format!("{what}, {view}: entries {from}..{to}, limit {limit}");
                let end = all.get(to).map(|p| &p.0[..]);
                let want: Pairs = all[from..to].iter().take(limit).cloned().collect();
                let packed = want
                    .iter()
                    .filter(|(k, _)| is_packed_key(&fx, k) && model[k] == fx.model[k])
                    .count() as u64;
                let d0 = decodes(&db);
                let got = ok(&w, || match view {
                    "now" => db.scan(&all[from].0, end, limit),
                    _ => db.scan_at(&snap, &all[from].0, end, limit),
                });
                same(&w, &got, &want);
                assert_eq!(decodes(&db) - d0, packed, "{w}: decodes");
            }
        }
        drop(snap);
        db.close().expect("close");
    }
}

/// A damaged packed value, with a dictionary and without: a `Db::scan` that stops before it reads
/// the model; one that reaches it is the error the iterator gives, naming the slot, with no pairs.
#[test]
fn db_scan_gives_the_iterators_error_for_a_damaged_packed_value() {
    for (layout, dict) in [
        (ValueLayout::Runs, true),
        (ValueLayout::Runs, false),
        (ilv4(), true),
        (ilv4(), false),
    ] {
        let base = Spec::new(Shape::L1, layout, dict);
        let i = packed_store(&base).packed().len() / 2;
        for p in [Plant::LenPlusOne, Plant::NoOps] {
            let fx = packed_store(&base.clone().plant(i, p));
            let bad = fx.nth_packed(i).key.clone();
            let what = format!("{}: {}", fx.what(), show(&bad));
            let db = fx.open_ok();
            let before: Pairs = live(&fx.model)
                .into_iter()
                .take_while(|(k, _)| *k < bad)
                .collect();
            let n = before.len();
            assert!(n > 0, "{what}: fixture: pairs before it");
            same(&what, &ok(&what, || db.scan(b"", None, n)), &before);
            same(
                &what,
                &ok(&what, || db.scan(b"", Some(&bad), usize::MAX)),
                &before,
            );
            let Err(Error::Corruption(want)) = scan_all(&db) else {
                panic!("{what}: the iterator reads past it");
            };
            assert!(
                want.contains(&format!("dictionary slot {}", u8::from(dict))),
                "{what}: {want}"
            );
            for limit in [n + 1, usize::MAX] {
                match no_panic(|| db.scan(b"", None, limit)) {
                    Ok(Err(Error::Corruption(got))) => {
                        assert_eq!(got, want, "{what}: limit {limit}");
                    }
                    other => panic!(
                        "{what}: limit {limit}: {:?}",
                        other.map(|r| r.map(|v| v.len()))
                    ),
                }
            }
            db.close().expect("close");
        }
    }
}

#[allow(dead_code)]
fn unused(_: usize) -> usize {
    PAGE_SIZE
}
