//! Other compactions of the same level still run. A bad table in L1 does
//! not stop the triggered L1 → L2 compactions of the other L1 tables:
//! `compaction::pick_triggered` passes over the refused candidate (the
//! pointer's table) to the next table of the level.
//!
//! The store: 4,000 keys merged by `compact_all` into L1 (several tables,
//! `table_bytes` well below the data; L1's target above it). The first L1
//! table rots one key page at rest. Reopened with L1's target below the
//! data (`Inline`): the first `compact` reads the bad table (the pointer
//! starts at table 0) and isolates it; later calls move the other L1
//! tables into L2 while the bad one stays in L1, as it is. Every key away
//! from the bad table reads back, a key on its bad page returns
//! `Corruption`, and the store stays writable.

mod audit_util;
mod bg_util;
mod isolate_util;
mod verify_util;

use gluon_storage::Options;
use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;

use isolate_util::{
    assert_bad, assert_writable, bad_numbers, is_corruption, key_index, open_with, page_keys,
    write_synced,
};
use verify_util::{PAGE, fill, in_page, key, key_page_near, rot_in, sim_tables, table_where};

const KEYS: u64 = 4_000;

fn opts(level_base_bytes: u64) -> Options {
    let mut o = verify_util::opts();
    o.background = Background::Inline;
    o.table_bytes = 128 << 10;
    o.level_base_bytes = level_base_bytes;
    o.level_multiplier = 64;
    o.l0_compaction_trigger = 4;
    o.l0_stop_trigger = 64;
    o
}

fn value(i: u64) -> Vec<u8> {
    fill(i.wrapping_mul(0x59B_F00D), 200)
}

#[test]
fn bad_l1_table_leaves_its_level_compacting() {
    let fs = SimFs::new();
    {
        let db = open_with(&fs, opts(64 << 20)).expect("build: open");
        for c in 0..KEYS / 100 {
            let pairs: Vec<_> = (c * 100..c * 100 + 100)
                .map(|i| (key(i), Some(value(i))))
                .collect();
            write_synced(&db, &pairs).expect("build: write");
        }
        db.compact_all().expect("build: compact_all");
        let shape = db.shape();
        assert_eq!(
            shape.tables.first().copied(),
            Some(0),
            "test bug: {shape:?}"
        );
        assert!(
            shape.tables.get(1).copied().unwrap_or(0) >= 4 && shape.tables.len() == 2,
            "test bug: want 4+ tables, all in L1: {shape:?}"
        );
        db.close().expect("build: close");
    }
    let ts = sim_tables(&fs);
    let t = table_where(&ts, "the first L1 table", |t| t.level == 1);
    let p = key_page_near(&t, 0.5);
    let bad_keys: Vec<u64> = page_keys(&t, p)
        .iter()
        .filter_map(|k| key_index(k))
        .collect();
    let rot = rot_in(&fs, &t.path, in_page(p, 0, PAGE));
    let ctx = format!("{rot:?}: key page {p} of L1 table {}", t.name);
    let in_bad_table = |i: u64| {
        let k = key(i);
        t.meta.smallest.as_slice() <= k.as_slice() && k.as_slice() <= t.meta.largest.as_slice()
    };

    // L1's target below its data: L1 → L2 is due. Another table size, so that
    // the tables are rewritten, and so read, not moved.
    let mut o = opts(256 << 10);
    o.table_bytes = 120 << 10;
    let db = open_with(&fs, o).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let l1_before = db.shape().tables.get(1).copied().unwrap_or(0);
    for call in 0..4 {
        db.compact()
            .unwrap_or_else(|e| panic!("{ctx}: compact call {call}: {e}"));
    }
    assert_bad(&db, t.meta.number, 1, &ctx);
    assert_eq!(bad_numbers(&db), vec![t.meta.number], "{ctx}");
    assert!(
        db.memory_usage().corrupt_refusals > 0,
        "{ctx}: no refusal counted"
    );
    let shape = db.shape();
    assert!(
        shape.tables.get(2).copied().unwrap_or(0) > 0,
        "{ctx}: no other L1 table moved into L2: {shape:?}"
    );
    assert!(
        shape.tables.get(1).copied().unwrap_or(0) < l1_before,
        "{ctx}: L1 did not shrink from {l1_before}: {shape:?}"
    );
    let now = sim_tables(&fs);
    assert!(
        now.iter()
            .any(|x| x.meta.number == t.meta.number && x.level == 1),
        "{ctx}: the bad table must stay in L1 as it is"
    );

    for i in (0..KEYS).filter(|&i| !in_bad_table(i)).step_by(7) {
        let got = db
            .get(&key(i))
            .unwrap_or_else(|e| panic!("{ctx}: get of key {i}: {e}"));
        assert_eq!(got, Some(value(i)), "{ctx}: key {i}");
    }
    let on_page = *bad_keys.first().expect("test bug: no key on the bad page");
    match db.get(&key(on_page)) {
        Err(e) if is_corruption(&e) => {}
        r => panic!("{ctx}: get of key {on_page} on the bad page: want Corruption, got {r:?}"),
    }
    assert_writable(&db, b"after-fallthrough", &ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}
