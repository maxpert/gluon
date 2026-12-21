//! Slice CD, C8 (design 06 §5.1-§5.5, §I.3.1, §I.8: "C8 decodes from the
//! key page or from the pages IL5 read"): packed `get` and `multi_get`.
//! The fixtures are `tests/cc_util`'s packed store and its twins; the
//! oracles are `tests/cd_util`'s (read both module docs).
//!
//! - **Differential:** every key (and keys no table holds) reads, through
//!   `get` and `multi_get`, what the raw twin (the uncompressed store the
//!   CB builder writes from the same entries) reads and what the model
//!   holds; L0 and L1, runs and ILV, with a dictionary and without; seeded
//!   orders mixing cache hits and misses.
//! - **Edges:** a stored value of 65,535 B (`PACKED_RUN_MAX`, kind 5, so it
//!   crosses pages), a kind 5 value that crosses a page boundary, an inline
//!   packed value stored at the cutoff (`C` = 512 B, kind 2), and one just
//!   above it (513 B, kind 5).
//! - **One decode per value returned** (the decode counter): a packed get
//!   is one decode on a cache miss, on a hit and with no block cache
//!   (read-through: every page read, none admitted); a raw value, a
//!   tombstone or a miss is none; `multi_get` is one per packed value.
//! - **Reads:** a cold get of an inline packed value (kind 2) on an ILV
//!   table whose map has no pair with the key's tag reads its key page
//!   alone (§5.2 "No second page"); every cold get, of every key, reads
//!   exactly what the stored twin's does (the layout is the same, so that
//!   is IL5's and design 04's counts), plus one read of the dictionary
//!   region, once, at the first packed read (§5.3 "Cold dictionary").
//! - **The cache holds stored pages:** after the same gets, the packed
//!   store's block cache holds what the stored twin's holds (usage,
//!   entries, the share's live bytes): no decoded byte is charged to it.
//! - **Corruption:** a value that fails F6, F7 or F9, a damaged value page
//!   under a packed value, and seeded byte flips anywhere in the packed
//!   table: `Err`, never a panic and never a wrong value.
//! - **CC minor 5 (`table_cache.rs`):** a corrupt dictionary is read once
//!   and remembered: packed gets of its slot are `Corruption` without
//!   reading the dictionary region again while the table stays loaded;
//!   raw gets are unaffected.
//!
//! Seeds: `GLUON_CC_SEEDS` (default 2), `GLUON_CC_SEED=n` replays one.
//! Every failure names its spec and seed.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test cd_get`.

mod audit_util;
mod cc_util;
mod cd_util;
mod verify_util;

use std::collections::BTreeSet;

use gluon_storage::db::ValueLayout;
use gluon_storage::fs::SimRng;
use gluon_storage::key::{key_hash, tag};
use gluon_storage::page::PAGE_SIZE;
use gluon_storage::{Db, Error};

use cc_util::*;
use cd_util::*;

// ───────────────────────────── helpers ─────────────────────────────

/// `db.get(k)` is `Ok(want)`; no panic.
#[track_caller]
fn get_is(db: &Db, k: &[u8], want: Option<&Vec<u8>>, what: &str) {
    match no_panic(|| db.get(k)) {
        Err(p) => panic!("{what}: get {} panicked: {p}", show(k)),
        Ok(Ok(got)) => assert!(
            got.as_ref() == want,
            "{what}: get {}: {:?} B, want {:?} B (a wrong value)",
            show(k),
            got.as_ref().map(Vec::len),
            want.map(Vec::len)
        ),
        Ok(Err(e)) => panic!("{what}: get {}: {e}", show(k)),
    }
}

/// `db.multi_get(keys)` answers `want` in order; no panic.
#[track_caller]
fn multi_is(db: &Db, keys: &[Vec<u8>], want: &[Option<Vec<u8>>], what: &str) {
    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let got = no_panic(|| db.multi_get(&refs))
        .unwrap_or_else(|p| panic!("{what}: multi_get panicked: {p}"))
        .unwrap_or_else(|e| panic!("{what}: multi_get of {} keys: {e}", keys.len()));
    assert_eq!(got.len(), keys.len(), "{what}: multi_get answers");
    for ((k, g), w) in keys.iter().zip(&got).zip(want) {
        assert!(
            g == w,
            "{what}: multi_get {}: {:?} B, want {:?} B",
            show(k),
            g.as_ref().map(Vec::len),
            w.as_ref().map(Vec::len)
        );
    }
}

/// The model's answer for `k` (absent keys: `None`).
fn want(fx: &Fixture, k: &[u8]) -> Option<Vec<u8>> {
    fx.model.get(k).cloned().flatten()
}

/// Every key of the fixture and the absent ones.
fn all_keys(fx: &Fixture) -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = fx.model.keys().cloned().collect();
    v.extend(absent_keys());
    v
}

/// The edge spec's entries (`cd_util::edge_spec`), checked: the 65,535 B
/// stored value (kind 5, crossing pages), the kind 2 value stored at `C`,
/// the kind 5 one at `C + 1`, and the other kind 5 values that cross a
/// page boundary (at least one).
fn edge_ents(fx: &Fixture) -> (Ent, Ent, Ent, Vec<Ent>) {
    let what = fx.what();
    let ent = |i: u64| {
        fx.ents
            .iter()
            .find(|e| e.key == key(i))
            .cloned()
            .unwrap_or_else(|| panic!("{what}: fixture: key {i}"))
    };
    let stored_len = |e: &Ent| match &e.form {
        Form::Packed { stored, .. } => stored.len(),
        _ => panic!("{what}: fixture: {} is not packed", show(&e.key)),
    };
    let (max, at_c, over_c) = (ent(EDGE_MAX), ent(EDGE_AT_C), ent(EDGE_OVER_C));
    assert_eq!(
        stored_len(&max),
        65_535,
        "{what}: fixture: the largest stored value"
    );
    assert!(
        max.is_kind5() && crosses_pages(fx, &max),
        "{what}: fixture: 65,535 B crosses pages"
    );
    assert!(
        at_c.is_kind2() && stored_len(&at_c) == C,
        "{what}: fixture: kind 2 at the cutoff"
    );
    assert!(
        over_c.is_kind5() && stored_len(&over_c) == C + 1,
        "{what}: fixture: kind 5 at C + 1"
    );
    let crossing: Vec<Ent> = fx
        .packed()
        .into_iter()
        .filter(|e| e.is_kind5() && e.key != max.key && crosses_pages(fx, e))
        .cloned()
        .collect();
    assert!(
        !crossing.is_empty(),
        "{what}: fixture: a kind 5 value that crosses pages"
    );
    (max, at_c, over_c, crossing)
}

/// The packed entries (indexes into `Fixture::packed`) stored inline
/// (kind 2) whose tag no out-of-line entry of the table shares (so no
/// get-map pair matches them, §I.3.1 step 3); at least 3.
fn free_tag_kind2(fx: &Fixture) -> Vec<usize> {
    let ool: BTreeSet<u8> = fx
        .ents
        .iter()
        .filter(|e| match &e.form {
            Form::Packed { .. } => e.is_kind5(),
            Form::Raw(v) => v.len() > C,
            Form::Tomb => false,
        })
        .map(|e| tag(key_hash(&e.key)))
        .collect();
    let free: Vec<usize> = (0..fx.packed().len())
        .filter(|&i| {
            let e = fx.nth_packed(i);
            e.is_kind2() && !ool.contains(&tag(key_hash(&e.key)))
        })
        .collect();
    assert!(
        free.len() >= 3,
        "{}: fixture: kind 2 keys with a free tag: {free:?}",
        fx.what()
    );
    free
}

// ───────────────────────────── the fixtures ─────────────────────────────

/// The fixtures hold what the tests below assume, checked with no packed
/// read (so this passes before C8 too): every spec's stored twin has the
/// packed table's layout and its raw twin builds; every edge spec (runs
/// and ILV, with a dictionary and without) holds its edge values, and its
/// stored twin has its layout; the ILV specs have kind 2 keys with a free
/// tag.
#[test]
fn fixtures_hold_what_the_tests_assume() {
    for spec in all_specs() {
        with_twin(&spec, Twin::Stored);
        with_twin(&spec, Twin::Raw);
    }
    for layout in [ValueLayout::Runs, ilv4()] {
        for dict in [true, false] {
            let spec = edge_spec(Spec::new(Shape::L1, layout, dict));
            let (fx, _) = with_twin(&spec, Twin::Stored);
            edge_ents(&fx);
        }
    }
    for spec in [
        Spec::new(Shape::L1, ilv4(), true),
        Spec::new(Shape::L1, ilv4(), false),
        Spec::new(Shape::L0, ilv4(), true),
    ] {
        free_tag_kind2(&packed_store(&spec));
    }
}

// ───────────────────────────── differential ─────────────────────────────

/// C8 "differential against an uncompressed store built from the same
/// entries (the CB builder)": every key, by `get` and by `multi_get`, in
/// key order and in seeded orders with seeded cache erasures (hits and
/// misses), answers what the raw twin answers and what the model holds.
#[test]
fn packed_gets_match_the_uncompressed_store() {
    for spec in all_specs() {
        let (fx, raw) = with_twin(&spec, Twin::Raw);
        let what = fx.what();
        let db = fx.open_ok();
        let rdb = raw.open_ok();
        let keys = all_keys(&fx);
        for k in &keys {
            let r = rdb
                .get(k)
                .unwrap_or_else(|e| panic!("{what}: the raw twin's get {}: {e}", show(k)));
            assert!(
                r == want(&fx, k),
                "{what}: test bug: the raw twin's {} is not the model's",
                show(k)
            );
            get_is(&db, k, r.as_ref(), &what);
        }
        let all: Vec<Option<Vec<u8>>> = keys.iter().map(|k| want(&fx, k)).collect();
        multi_is(&db, &keys, &all, &what);
        for seed in seeds(2) {
            let what = format!("{what}, seed {seed}");
            let mut r = SimRng::new(seed ^ 0xCD_0001);
            let mut order = keys.clone();
            for i in (1..order.len()).rev() {
                order.swap(i, r.below(i as u64 + 1) as usize);
            }
            for k in &order {
                if r.below(3) == 0 {
                    cold(&db, &fx);
                }
                get_is(&db, k, want(&fx, k).as_ref(), &what);
            }
            let batch: Vec<Vec<u8>> = order
                .iter()
                .take(1 + r.below(40) as usize)
                .cloned()
                .collect();
            let w: Vec<Option<Vec<u8>>> = batch.iter().map(|k| want(&fx, k)).collect();
            cold(&db, &fx);
            multi_is(&db, &batch, &w, &format!("{what}, cold multi_get"));
            multi_is(&db, &batch, &w, &format!("{what}, warm multi_get"));
        }
        db.close().expect("close");
        rdb.close().expect("close");
    }
}

/// C8 edges: a 65,535 B stored value (kind 5, crossing pages), a kind 5
/// value of the base fixture that crosses a page boundary, a kind 2 value
/// stored at the cutoff and a kind 5 one just above it read back exactly,
/// cold and warm, by `get` and `multi_get`; runs and ILV, with a
/// dictionary and without.
#[test]
fn edge_values_read_back() {
    for layout in [ValueLayout::Runs, ilv4()] {
        for dict in [true, false] {
            let fx = packed_store(&edge_spec(Spec::new(Shape::L1, layout, dict)));
            let what = fx.what();
            let (max, at_c, over_c, crossing) = edge_ents(&fx);
            let mut keys = vec![max.key.clone(), at_c.key.clone(), over_c.key.clone()];
            keys.extend(crossing.iter().map(|e| e.key.clone()));
            let db = fx.open_ok();
            for pass in ["cold", "warm"] {
                for k in &keys {
                    if pass == "cold" {
                        cold(&db, &fx);
                    }
                    get_is(&db, k, want(&fx, k).as_ref(), &format!("{what}, {pass}"));
                }
            }
            let w: Vec<Option<Vec<u8>>> = keys.iter().map(|k| want(&fx, k)).collect();
            cold(&db, &fx);
            multi_is(&db, &keys, &w, &format!("{what}, multi_get"));
            for k in fx.model.keys() {
                get_is(&db, k, want(&fx, k).as_ref(), &what);
            }
            db.close().expect("close");
        }
    }
}

// ───────────────────────────── one decode per value ─────────────────────────────

/// C8 "a get decodes exactly one value (a decode counter), on a cache hit,
/// on a miss and on read-through": +1 per packed get (cold, warm, and with
/// no block cache), +0 for a raw value, a tombstone or a key no table
/// holds, +n for a `multi_get` of n packed keys.
#[test]
fn a_get_decodes_exactly_one_value() {
    for spec in [
        Spec::new(Shape::L1, ValueLayout::Runs, true),
        Spec::new(Shape::L0, ilv4(), false),
        Spec::new(Shape::L0, ValueLayout::Runs, false),
        Spec::new(Shape::L1, ilv4(), true),
    ] {
        let fx = packed_store(&spec);
        for cache in [true, false] {
            let what = format!("{}, block cache {cache}", fx.what());
            let mut o = fx.opts.clone();
            if !cache {
                o.block_cache_bytes = 0;
            }
            let db = Db::open(fx.dyn_fs(), verify_util::dir(), o)
                .unwrap_or_else(|e| panic!("{what}: open: {e}"));
            let packed = fx.packed_keys();
            for k in &packed {
                for pass in ["miss", "hit"] {
                    if pass == "miss" {
                        cold(&db, &fx);
                    }
                    let d0 = decodes(&db);
                    get_is(&db, k, want(&fx, k).as_ref(), &what);
                    assert_eq!(
                        decodes(&db) - d0,
                        1,
                        "{what}: a get of packed {} ({pass}) decodes exactly one value",
                        show(k)
                    );
                }
            }
            let mut others = fx.raw_keys();
            others.extend(fx.tomb_keys());
            others.extend(absent_keys());
            for k in &others {
                let d0 = decodes(&db);
                get_is(&db, k, want(&fx, k).as_ref(), &what);
                assert_eq!(
                    decodes(&db) - d0,
                    0,
                    "{what}: a get of {} decodes nothing",
                    show(k)
                );
            }
            let w: Vec<Option<Vec<u8>>> = packed.iter().map(|k| want(&fx, k)).collect();
            for pass in ["miss", "hit"] {
                if pass == "miss" {
                    cold(&db, &fx);
                }
                let d0 = decodes(&db);
                multi_is(&db, &packed, &w, &what);
                assert_eq!(
                    decodes(&db) - d0,
                    packed.len() as u64,
                    "{what}: multi_get of {} packed keys ({pass}): one decode each",
                    packed.len()
                );
            }
            db.close().expect("close");
        }
    }
}

// ───────────────────────────── reads ─────────────────────────────

/// C8 "a get of an inline packed value reads exactly the key page": on an
/// ILV table, a cold get of a kind 2 key whose tag no out-of-line entry of
/// the table shares (so no map pair matches it, §I.3.1 step 3) reads its
/// key page alone, one page; the first packed get after the open also
/// reads the dictionary region once (+1, a cold dictionary), and no later
/// get reads it again.
#[test]
fn an_inline_packed_get_reads_the_key_page_alone() {
    for spec in [
        Spec::new(Shape::L1, ilv4(), true),
        Spec::new(Shape::L1, ilv4(), false),
        Spec::new(Shape::L0, ilv4(), true),
    ] {
        let fx = packed_store(&spec);
        let what = fx.what();
        let free = free_tag_kind2(&fx);
        let (db, log) = open_logged(&fx, read_opts(&fx, |_| {}));
        let mut dict_total = 0usize;
        for (n, &i) in free.iter().enumerate() {
            let e = fx.nth_packed(i).clone();
            let kp = fx.key_page_of_kind2(i);
            cold(&db, &fx);
            log.clear();
            get_is(&db, &e.key, want(&fx, &e.key).as_ref(), &what);
            let ios = log.take();
            assert!(
                ios.iter().all(|r| r.table == fx.table.meta.number),
                "{what}: get {}: reads of another table: {ios:?}",
                show(&e.key)
            );
            assert_eq!(
                group_reads(&fx.table, &ios),
                vec![(kp, 1)],
                "{what}: cold get of kind 2 {}: its key page {kp} alone",
                show(&e.key)
            );
            let d = dict_reads(&fx.table, &ios);
            if n == 0 {
                assert_eq!(
                    d,
                    usize::from(fx.spec.dict),
                    "{what}: the first packed get reads the dictionary region once (cold dictionary)"
                );
            }
            dict_total += d;
            let other = ios.len() - group_reads(&fx.table, &ios).len() - d;
            assert_eq!(
                other,
                0,
                "{what}: get {}: no other read: {ios:?}",
                show(&e.key)
            );
        }
        assert_eq!(
            dict_total,
            usize::from(fx.spec.dict),
            "{what}: the dictionary region is read once in all"
        );
        db.close().expect("close");
    }
}

/// C8 "a get of a packed out-of-line value reads IL5's counts" (and, on a
/// runs table, design 04's): every cold get, of every key (kinds 2 and 5,
/// raw, tombstones, misses), makes exactly the group-region reads of the
/// same get on the stored twin, whose layout is the packed table's; the
/// only other reads are of the dictionary region: one, at the first packed
/// get, with a dictionary; none without. Then a warm pass reads nothing
/// either store does not.
#[test]
fn packed_gets_read_what_the_stored_twin_reads() {
    for spec in all_specs() {
        let (fx, tw) = with_twin(&spec, Twin::Stored);
        let what = fx.what();
        let (db, log) = open_logged(&fx, read_opts(&fx, |_| {}));
        let (tdb, tlog) = open_logged(&tw, read_opts(&tw, |_| {}));
        let mut dict_total = 0usize;
        for pass in ["cold", "warm"] {
            for k in all_keys(&fx) {
                if pass == "cold" {
                    cold(&db, &fx);
                    cold(&tdb, &tw);
                }
                log.clear();
                tlog.clear();
                get_is(&db, &k, want(&fx, &k).as_ref(), &what);
                get_is(
                    &tdb,
                    &k,
                    tw.model.get(&k).cloned().flatten().as_ref(),
                    &tw.what(),
                );
                let (ios, tios) = (log.take(), tlog.take());
                let d = dict_reads(&fx.table, &ios);
                dict_total += d;
                let strip = |v: &[cd_util::Io],
                             t: &verify_util::TableInfo|
                 -> Vec<(u64, u64, u64)> {
                    let c = &t.footer.codec;
                    let lo = u64::from(c.dict_first) * PAGE_SIZE as u64;
                    let hi = lo + u64::from(c.dict_pages) * PAGE_SIZE as u64;
                    v.iter()
                        .filter(|r| {
                            !(r.table == t.meta.number
                                && c.dict_pages > 0
                                && r.offset < hi
                                && r.offset + r.len > lo)
                        })
                        .filter(|r| {
                            r.table != t.meta.number
                                || r.offset / (PAGE_SIZE as u64) < u64::from(t.footer.group_pages)
                        })
                        .map(|r| (r.table, r.offset, r.len))
                        .collect()
                };
                assert_eq!(
                    strip(&ios, &fx.table),
                    strip(&tios, &tw.table),
                    "{what}: {pass} get {}: the packed store's reads (left) are the stored twin's (right), \
                     the dictionary region aside",
                    show(&k)
                );
                let meta_reads = |v: &[cd_util::Io], t: &verify_util::TableInfo| {
                    v.iter()
                        .filter(|r| {
                            r.table == t.meta.number
                                && r.offset / (PAGE_SIZE as u64) >= u64::from(t.footer.group_pages)
                        })
                        .count()
                };
                assert_eq!(
                    meta_reads(&ios, &fx.table) - d,
                    meta_reads(&tios, &tw.table),
                    "{what}: {pass} get {}: reads past the group region, the dictionary region aside",
                    show(&k)
                );
            }
        }
        assert_eq!(
            dict_total,
            usize::from(fx.spec.dict),
            "{what}: the dictionary region is read once (the first packed get), else never"
        );
        db.close().expect("close");
        tdb.close().expect("close");
    }
}

/// C8 "the cache holds only stored pages: no decoded bytes are charged to
/// the page share": after the same gets (every key twice, then one
/// `multi_get` of all), the packed store's block cache holds exactly what
/// the stored twin's holds: usage, entries and the share's live bytes.
#[test]
fn the_cache_holds_stored_pages_only() {
    for spec in all_specs() {
        let (fx, tw) = with_twin(&spec, Twin::Stored);
        let what = fx.what();
        let o = read_opts(&fx, |o| o.block_cache_bytes = 8 << 20);
        let db = Db::open(fx.dyn_fs(), verify_util::dir(), o.clone()).expect("open");
        let tdb = Db::open(tw.dyn_fs(), verify_util::dir(), o).expect("open");
        let keys = all_keys(&fx);
        for round in 0..2 {
            for k in &keys {
                get_is(&db, k, want(&fx, k).as_ref(), &what);
                tdb.get(k).expect("twin get");
            }
            let shape = |d: &Db| {
                (
                    d.cache_usage(),
                    d.cache_entries(),
                    d.memory_usage().block_cache.live,
                )
            };
            assert_eq!(
                shape(&db),
                shape(&tdb),
                "{what}: round {round}: (cache usage, entries, block cache live) of the packed store \
                 (left) and the stored twin (right)"
            );
        }
        let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
        db.multi_get(&refs)
            .unwrap_or_else(|e| panic!("{what}: multi_get: {e}"));
        tdb.multi_get(&refs).expect("twin multi_get");
        assert_eq!(
            (db.cache_usage(), db.cache_entries()),
            (tdb.cache_usage(), tdb.cache_entries()),
            "{what}: after multi_get"
        );
        db.close().expect("close");
        tdb.close().expect("close");
    }
}

// ───────────────────────────── corruption ─────────────────────────────

/// Corrupt input is an error, never a panic: a get (and a `multi_get`
/// holding the key) of a packed value that fails F7 (`LenPlusOne`), F9
/// (`Trailing`) or F6 (`plant_f6`), or whose value page is damaged, is
/// `Err(Corruption)`; every other key still reads the model.
#[test]
fn bad_packed_values_are_corruption_never_a_panic() {
    for layout in [ValueLayout::Runs, ilv4()] {
        let base = Spec::new(Shape::L1, layout, true);
        let b = packed_store(&base);
        let (k2, k5) = (b.first_kind2(), b.first_kind5());
        // (what, fixture, the bad key, whether every other key must read
        // the model: not when a value page is damaged, which other
        // out-of-line values may share).
        let mut cases: Vec<(String, Fixture, Vec<u8>, bool)> = Vec::new();
        for (i, p) in [
            (k2, Plant::LenPlusOne),
            (k5, Plant::LenPlusOne),
            (k5, Plant::Trailing),
        ] {
            let fx = packed_store(&base.clone().plant(i, p));
            let k = fx.nth_packed(i).key.clone();
            cases.push((format!("{} entry {i}", fx.what()), fx, k, true));
        }
        {
            let fx = packed_store(&base);
            plant_f6(&fx, k2);
            let k = fx.nth_packed(k2).key.clone();
            cases.push((format!("{} F6 on entry {k2}", fx.what()), fx, k, true));
        }
        {
            let fx = packed_store(&base);
            let e = fx
                .packed()
                .into_iter()
                .find(|e| e.is_kind5() && stored_at(&fx, e).is_some())
                .cloned()
                .expect("fixture: a kind 5 value contiguous in the file");
            let at = stored_at(&fx, &e).unwrap() + 20;
            edit_byte(&fx, (at / PAGE_SIZE) as u32, at % PAGE_SIZE, |x| x ^ 0x10);
            cases.push((
                format!("{} value page under {}", fx.what(), show(&e.key)),
                fx,
                e.key,
                false,
            ));
        }
        for (what, fx, bad, strict) in cases {
            let db = fx.open_ok();
            for pass in ["cold", "warm"] {
                cold(&db, &fx);
                match no_panic(|| db.get(&bad)) {
                    Err(p) => panic!("{what}: get panicked: {p}"),
                    Ok(Err(Error::Corruption(_))) => {}
                    Ok(other) => panic!(
                        "{what}: {pass} get {}: want Corruption, got {:?}",
                        show(&bad),
                        other.map(|v| v.map(|v| v.len()))
                    ),
                }
                let raw0 = fx.raw_keys()[0].clone();
                let ks = [bad.as_slice(), raw0.as_slice()];
                match no_panic(|| db.multi_get(&ks)) {
                    Err(p) => panic!("{what}: multi_get panicked: {p}"),
                    Ok(Err(Error::Corruption(_))) => {}
                    Ok(other) => panic!(
                        "{what}: {pass} multi_get: want Corruption, got {:?}",
                        other.map(|v| v.len())
                    ),
                }
            }
            for e in fx.ents.iter().filter(|e| e.key != bad) {
                let out_of_line = match &e.form {
                    Form::Packed { .. } => e.is_kind5(),
                    Form::Raw(v) => v.len() > C,
                    Form::Tomb => false,
                };
                if strict || !out_of_line {
                    get_is(&db, &e.key, want(&fx, &e.key).as_ref(), &what);
                } else {
                    match no_panic(|| db.get(&e.key)) {
                        Err(p) => panic!("{what}: get {} panicked: {p}", show(&e.key)),
                        Ok(Ok(v)) => assert!(
                            v == want(&fx, &e.key),
                            "{what}: get {}: a wrong value",
                            show(&e.key)
                        ),
                        Ok(Err(_)) => {}
                    }
                }
            }
            db.close().expect("close");
        }
    }
}

/// Seeded byte flips anywhere in the packed table (key pages, value pages,
/// the dictionary region, the large region, the filter, the index, the
/// footer): the open and every get are `Ok` with the model's answer or
/// `Err`, never a panic and never a wrong value.
#[test]
fn flipped_bytes_in_a_packed_table_never_panic_or_lie() {
    for seed in seeds(6) {
        for spec in [
            Spec::new(Shape::L1, ValueLayout::Runs, true),
            Spec::new(Shape::L1, ilv4(), true),
        ] {
            let fx = packed_store(&spec);
            let mut r = SimRng::new(seed ^ 0xCD_F11B);
            let n = fx.table.bytes.len();
            let at = r.below(n as u64) as usize;
            let bit = 1u8 << r.below(8);
            edit_byte(&fx, (at / PAGE_SIZE) as u32, at % PAGE_SIZE, |x| x ^ bit);
            let what = format!("{}, seed {seed}: byte {at} ^ {bit:#x}", fx.what());
            let db = match no_panic(|| fx.open()) {
                Err(p) => panic!("{what}: open panicked: {p}"),
                Ok(Err(_)) => continue,
                Ok(Ok(db)) => db,
            };
            for k in all_keys(&fx) {
                match no_panic(|| db.get(&k)) {
                    Err(p) => panic!("{what}: get {} panicked: {p}", show(&k)),
                    Ok(Ok(v)) => assert!(
                        v == want(&fx, &k),
                        "{what}: get {}: a wrong value ({:?} B)",
                        show(&k),
                        v.map(|v| v.len())
                    ),
                    Ok(Err(_)) => {}
                }
            }
            db.close().expect("close");
        }
    }
}

/// CC review minor 5 (`LoadedTable::load_dicts`): a corrupt dictionary is
/// read once and remembered. With the dictionary page damaged (F14),
/// packed gets are `Corruption`, the first reads the dictionary region and
/// none of the next nine read it again (a negative result kept while the
/// table stays loaded); raw keys and tombstones read the model before and
/// after.
#[test]
fn corrupt_dictionary_is_read_once_and_remembered() {
    for spec in [
        Spec::new(Shape::L1, ValueLayout::Runs, true),
        Spec::new(Shape::L0, ilv4(), true),
    ] {
        let fx = packed_store(&spec);
        edit_byte(&fx, dict_page(&fx), 100, |b| b ^ 0x20);
        let what = format!("{}: dictionary page damaged", fx.what());
        let (db, log) = open_logged(&fx, read_opts(&fx, |_| {}));
        let mut others = fx.raw_keys();
        others.extend(fx.tomb_keys());
        for k in &others {
            get_is(&db, k, want(&fx, k).as_ref(), &what);
        }
        log.clear();
        for k in fx.packed_keys().iter().take(10) {
            match no_panic(|| db.get(k)) {
                Err(p) => panic!("{what}: get {} panicked: {p}", show(k)),
                Ok(Err(Error::Corruption(_))) => {}
                Ok(other) => panic!(
                    "{what}: get {}: want Corruption, got {:?}",
                    show(k),
                    other.map(|v| v.map(|v| v.len()))
                ),
            }
        }
        let ios = log.take();
        assert_eq!(
            dict_reads(&fx.table, &ios),
            1,
            "{what}: 10 packed gets read the dictionary region once in all: {ios:?}"
        );
        for k in &others {
            get_is(&db, k, want(&fx, k).as_ref(), &format!("{what}, after"));
        }
        db.close().expect("close");
    }
}
