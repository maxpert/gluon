//! Slice IL4 (design 06 revision 7, §I.3, §I.8 IL4): gets, `multi_get`,
//! forward and reverse iterators and compaction inputs answer right on ILV
//! tables, against a `BTreeMap` model.
//!
//! - `boundary_fixture_reads`: one ILV table whose layout is fixed
//!   (`tests/ilv_read_util`: a key page with no range between a carried
//!   page and its user, a page shared by four key pages, one shared by two
//!   with a key page between, the table-end pad), read with get, seek,
//!   next, prev and `seek_for_prev` at every key; then `compact_all`
//!   (a compaction whose input is that ILV table) and the same reads.
//! - `model_with_layouts_switched_between_flushes`: random puts (empty,
//!   inline, out-of-line and large values), overwrites, deletes, range
//!   deletes and a held snapshot, with `value_layout` switched between
//!   flushes (each round reopens the store), so levels mix both layouts and
//!   compactions read both; every flushed table has the layout of its
//!   round. Then `compact_all` under each layout converts every table.
//!
//! Seeds: `GLUON_ILV3_SEED` replays one, else `0..GLUON_ILV3_SEEDS`
//! (default 3). Every failure names its seed.

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_read_util;
mod ilv_util;
mod verify_util;

use gluon_storage::WriteBatch;
use gluon_storage::fs::{SimFs, SimRng};
use ilv_read_util::*;

#[test]
fn boundary_fixture_reads() {
    boundary_reads();
}

fn value(rng: &mut SimRng) -> Vec<u8> {
    let len = match rng.below(20) {
        0 => 0,
        1..=6 => 1 + rng.below(100),
        7..=18 => 600 + rng.below(4400),
        _ => 65_537 + rng.below(8000),
    } as usize;
    Mix(rng.next_u64()).bytes(len)
}

fn mkey(i: u64) -> Vec<u8> {
    format!("m{i:04}").into_bytes()
}

fn one_seed(seed: u64) {
    let ctx = |s: &str| format!("seed {seed} (GLUON_ILV3_SEED={seed}): {s}");
    let mut rng = SimRng::new(seed ^ 0x114_0002);
    let fs = SimFs::new();
    let mut model = Model::new();
    let probe: Vec<Vec<u8>> = (0..220).map(mkey).collect();
    let mut seen_ilv = false;
    let mut seen_runs = false;
    for round in 0..6u64 {
        let layout = if round % 2 == 1 {
            ilv(1 + rng.below(16) as u8)
        } else {
            ValueLayout::Runs
        };
        let mut o = opts(layout);
        o.l0_compaction_trigger = 3;
        let db = open(&fs, o).unwrap_or_else(|e| panic!("{}", ctx(&format!("open: {e}"))));
        let mut snap = None;
        for op in 0..80u64 {
            if op == 40 {
                snap = Some((db.snapshot(), model.clone()));
            }
            let k = mkey(rng.below(200));
            let mut b = WriteBatch::new();
            match rng.below(10) {
                0 => {
                    b.delete(&k);
                    model.remove(&k);
                }
                1 if rng.chance(1, 3) => {
                    let end = mkey(rng.below(200));
                    let (s, e) = if k < end { (k, end) } else { (end, k) };
                    if s < e {
                        db.delete_range(&s, Some(&e)).unwrap_or_else(|err| {
                            panic!("{}", ctx(&format!("delete_range: {err}")))
                        });
                        let gone: Vec<Vec<u8>> = model
                            .range(s.clone()..e.clone())
                            .map(|(k, _)| k.clone())
                            .collect();
                        for g in gone {
                            model.remove(&g);
                        }
                    }
                    continue;
                }
                _ => {
                    let v = value(&mut rng);
                    b.put(&k, &v);
                    model.insert(k, v);
                }
            }
            db.write(&b, false)
                .unwrap_or_else(|e| panic!("{}", ctx(&format!("write: {e}"))));
        }
        let before = table_files(&fs);
        db.flush()
            .unwrap_or_else(|e| panic!("{}", ctx(&format!("flush: {e}"))));
        let what = ctx(&format!("round {round}, {layout:?}"));
        // The table this flush wrote has the round's layout.
        let ts = verify_util::sim_tables(&fs);
        for t in ts
            .iter()
            .filter(|t| !before.contains(&t.name) && t.level == 0)
        {
            assert_eq!(
                is_ilv(t),
                layout != ValueLayout::Runs,
                "{what}: the flushed table {} has the round's layout",
                t.name
            );
        }
        for t in &ts {
            if is_ilv(t) {
                seen_ilv = true;
                let _ = read_table(t, None);
            } else {
                seen_runs = true;
            }
        }
        check_reads(&db, &model, None, &probe, &what);
        if let Some((s, m)) = &snap {
            check_reads(&db, m, Some(s), &probe, &format!("{what}, at the snapshot"));
        }
        drop(snap);
        db.close()
            .unwrap_or_else(|e| panic!("{}", ctx(&format!("close: {e}"))));
    }
    assert!(
        seen_ilv && seen_runs,
        "{}",
        ctx("the store held both layouts")
    );
    // compact_all converts every table to the current layout.
    for layout in [ilv(4), ValueLayout::Runs] {
        let db =
            open(&fs, opts(layout)).unwrap_or_else(|e| panic!("{}", ctx(&format!("open: {e}"))));
        db.compact_all()
            .unwrap_or_else(|e| panic!("{}", ctx(&format!("compact_all under {layout:?}: {e}"))));
        let what = ctx(&format!("after compact_all under {layout:?}"));
        check_reads(&db, &model, None, &probe, &what);
        db.close().unwrap();
        for t in verify_util::sim_tables(&fs) {
            assert_eq!(
                is_ilv(&t),
                layout != ValueLayout::Runs,
                "{what}: table {}",
                t.name
            );
        }
    }
}

#[test]
fn model_with_layouts_switched_between_flushes() {
    for seed in seeds(3) {
        one_seed(seed);
    }
}
