//! Each table's dictionary as evictable metadata: it is charged to the
//! table's metadata on the first read of a packed value, not on a raw read,
//! once, and released when the table is evicted. Under 8 reader threads and an
//! evicting thread, every read is exact, the metadata share's live bytes stay
//! within one load's charge (with the dictionary) and the readers' scratch
//! above the baseline at every read, and come back to the baseline after a
//! final eviction (no charge leaked or doubled).
//!
//! Seeds: `GLUON_CC_SEEDS` (default 4), `GLUON_CC_SEED=n` replays one.
//!
//! Run: `cargo test -p gluon-storage --release --test cc_dict_charge`.

mod audit_util;
mod cc_util;
mod verify_util;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use gluon_storage::db::ValueLayout;
use gluon_storage::fs::SimRng;
use gluon_storage::{Db, Options};

use cc_util::*;

/// The fixture's options with a metadata share small enough that its
/// table loads Full but unpinned (above a quarter of the share), with room
/// for the dictionary: the share's other bytes, plus four times the
/// table's Full charge and the dictionary. Opens the store once to
/// measure, and checks the shape.
fn unpinned(fx: &Fixture) -> Options {
    let n = fx.table.meta.number;
    let dict_len = u64::from(fx.table.footer.codec.dicts[0].len);
    let (other, full) = {
        let db = fx.open_ok();
        db.check_table_cache().expect("load every table");
        let cs = db.table_charges();
        let t = cs
            .iter()
            .find(|c| c.number == n)
            .copied()
            .expect("fixture: the table loaded");
        let tables: u64 = cs.iter().map(|c| c.charge).sum();
        let other = db.memory_usage().metadata.live - tables;
        db.close().expect("close");
        (other, t.wanted)
    };
    let mut o = fx.opts.clone();
    o.metadata_limit = Some(other + 4 * (full + dict_len));
    let db = Db::open(fx.dyn_fs(), verify_util::dir(), o.clone()).expect("open");
    db.check_table_cache().expect("load every table");
    let c = db
        .table_charges()
        .into_iter()
        .find(|c| c.number == n)
        .expect("fixture: the table loaded");
    assert!(
        c.form == gluon_storage::table_cache::TableForm::Full && !c.pinned,
        "fixture: the packed table is not Full and unpinned: {c:?}"
    );
    db.close().expect("close");
    o
}

fn charge_of(db: &Db, n: u64) -> Option<u64> {
    db.table_charges()
        .into_iter()
        .find(|c| c.number == n)
        .map(|c| c.charge)
}

/// A table's dictionary bytes are charged to the table's metadata on the first read of a packed
/// value under the slot, once; a raw read does not load it; freed when the table is evicted.
#[test]
fn dictionary_is_metadata_charged_at_packed_page_in_and_freed_on_eviction() {
    let fx = packed_store(&Spec::new(Shape::L1, ValueLayout::Runs, true));
    let dict_len = fx.table.footer.codec.dicts[0].len as u64;
    let n = fx.table.meta.number;
    let db = Db::open(fx.dyn_fs(), verify_util::dir(), unpinned(&fx)).expect("open");
    db.empty_table_cache();
    assert_eq!(charge_of(&db, n), None, "fixture: the L1 table unloaded");
    let raw = fx.raw_keys();
    let packed = fx.packed_keys();
    check_get(&db, &raw[0], fx.model[&raw[0]].as_ref(), false, "raw read");
    let c1 = charge_of(&db, n).expect("loaded by the raw read");
    check_get(&db, &raw[1], fx.model[&raw[1]].as_ref(), false, "raw read");
    assert_eq!(
        charge_of(&db, n),
        Some(c1),
        "a raw read loads no dictionary"
    );
    check_get(
        &db,
        &packed[0],
        fx.model[&packed[0]].as_ref(),
        false,
        "packed read",
    );
    let c2 = charge_of(&db, n).expect("still loaded");
    assert!(
        c2 >= c1 + dict_len,
        "the first packed read charges the dictionary ({dict_len} B): {c1} → {c2}"
    );
    check_get(
        &db,
        &packed[1],
        fx.model[&packed[1]].as_ref(),
        false,
        "packed read",
    );
    assert_eq!(charge_of(&db, n), Some(c2), "charged once");
    assert!(db.empty_table_cache() >= 1, "evicted");
    assert_eq!(charge_of(&db, n), None, "released with the table");
    check_get(
        &db,
        &raw[0],
        fx.model[&raw[0]].as_ref(),
        false,
        "raw read again",
    );
    assert_eq!(
        charge_of(&db, n),
        Some(c1),
        "reloaded without the dictionary"
    );
    db.close().unwrap();
}

/// Metadata-share invariant: 8 readers of packed and raw keys and one thread evicting; every read
/// answers the model exactly; at every read the metadata share's live bytes stay within the
/// baseline plus one load of the table with its dictionary plus each reader's scratch (64 KiB
/// stored, 64 KiB decoded), so no charge leaks or doubles on the way; after a final eviction they
/// are back to the baseline.
#[test]
fn dictionary_charges_balance_under_8_threads() {
    for seed in seeds(4) {
        let fx = packed_store(&Spec::new(Shape::L1, ValueLayout::Runs, true));
        let db = Arc::new(Db::open(fx.dyn_fs(), verify_util::dir(), unpinned(&fx)).expect("open"));
        // One load with the dictionary: its charge.
        let pk = fx.packed_keys()[0].clone();
        check_get(
            &db,
            &pk,
            fx.model[&pk].as_ref(),
            false,
            "fixture: packed read",
        );
        let full = charge_of(&db, fx.table.meta.number).expect("fixture: loaded");
        db.empty_table_cache();
        assert!(
            db.table_charges().is_empty(),
            "seed {seed}: fixture: the table unloaded"
        );
        let base = db.memory_usage().metadata.live;
        let bound = base + full + 8 * 2 * 65_536;
        let keys: Arc<Vec<Vec<u8>>> = Arc::new(fx.model.keys().cloned().collect());
        let model = Arc::new(fx.model.clone());
        let stop = Arc::new(AtomicBool::new(false));
        let bad = Arc::new(AtomicU64::new(0));
        let evict = {
            let (db, stop) = (Arc::clone(&db), Arc::clone(&stop));
            std::thread::spawn(move || {
                let mut n = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    n += db.empty_table_cache();
                    std::thread::yield_now();
                }
                n
            })
        };
        let hs: Vec<_> = (0..8u64)
            .map(|t| {
                let (db, keys, model, bad) = (
                    Arc::clone(&db),
                    Arc::clone(&keys),
                    Arc::clone(&model),
                    Arc::clone(&bad),
                );
                std::thread::spawn(move || {
                    let mut r = SimRng::new(seed ^ (t << 40) ^ 0x0CC7);
                    for _ in 0..150 {
                        let k = &keys[r.below(keys.len() as u64) as usize];
                        match db.get(k) {
                            Ok(v) if v.as_ref() == model[k].as_ref() => {}
                            _ => {
                                bad.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                        let u = db.memory_usage();
                        if u.metadata.live > bound {
                            bad.fetch_add(1 << 48, Ordering::Relaxed);
                        }
                    }
                })
            })
            .collect();
        for h in hs {
            h.join()
                .unwrap_or_else(|_| panic!("seed {seed}: a reader panicked"));
        }
        stop.store(true, Ordering::Relaxed);
        evict.join().expect("evictor");
        let b = bad.load(Ordering::Relaxed);
        assert_eq!(
            (b & 0xFFFF_FFFF, b >> 48),
            (0, 0),
            "seed {seed}: (wrong reads, metadata live above {bound} B = base {base}              + one load {full} + 8 readers' scratch)"
        );
        db.empty_table_cache();
        let u = db.memory_usage();
        assert_eq!(
            u.metadata.live, base,
            "seed {seed}: metadata live back to the baseline after eviction: {u:?}"
        );
        Arc::into_inner(db).expect("sole owner").close().unwrap();
    }
}
