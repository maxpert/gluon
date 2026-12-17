//! Slice 059b §4 test 3 (`the design notes`):
//! other levels keep compacting. A bad table in L2 does not stop L0 → L1
//! compactions, whose picks exclude it.
//!
//! The store: 2,000 keys merged by `compact_all` into one L2 table (L1's
//! target is below the data, L2's above it; one table, since `table_bytes`
//! is above the data). One key page of it rots at rest. Then, `Inline`,
//! rounds of rewrites over its key range, two flushes each (the L0
//! trigger is 2): each round's L0 → L1 compaction runs, and L1 grows past
//! its target, so the triggered L1 → L2 pick, which overlaps the one L2
//! table, reads the bad page. That pick is refused and the table isolated
//! (level 2); every flush succeeds, the store is never poisoned, L0 is
//! emptied by every round, and the newest values read back.

mod audit_util;
mod bg_util;
mod isolate_util;
mod verify_util;

use gluon_storage::Options;
use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;

use isolate_util::{assert_bad, assert_writable, bad_numbers, open_with, write_synced};
use verify_util::{PAGE, fill, in_page, key, key_page_near, rot_in, sim_tables};

const KEYS: u64 = 2_000;
const ROUNDS: u64 = 5;

fn opts3() -> Options {
    let mut o = verify_util::opts();
    o.background = Background::Inline;
    o.table_bytes = 8 << 20;
    o.level_base_bytes = 128 << 10;
    o.level_multiplier = 8;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 64;
    o
}

fn value(i: u64, round: u64) -> Vec<u8> {
    fill(i.wrapping_mul(0x3_0059) ^ (round << 48), 200)
}

#[test]
fn bad_l2_table_leaves_l0_compacting() {
    let fs = SimFs::new();
    {
        let db = open_with(&fs, opts3()).expect("build: open");
        for c in 0..KEYS / 100 {
            let pairs: Vec<_> = (c * 100..c * 100 + 100)
                .map(|i| (key(i), Some(value(i, 0))))
                .collect();
            write_synced(&db, &pairs).expect("build: write");
        }
        db.compact_all().expect("build: compact_all");
        let shape = db.shape();
        assert_eq!(
            shape.tables.iter().take(2).sum::<usize>(),
            0,
            "test bug: L0 and L1 must be empty: {shape:?}"
        );
        assert_eq!(
            shape.tables.get(2).copied(),
            Some(1),
            "test bug: want one L2 table: {shape:?}"
        );
        db.close().expect("build: close");
    }
    let ts = sim_tables(&fs);
    let t = ts[0].clone();
    assert_eq!(t.level, 2, "test bug: the table is in L2");
    let p = key_page_near(&t, 0.5);
    let rot = rot_in(&fs, &t.path, in_page(p, 0, PAGE));
    let ctx = format!("test 3: {rot:?}: key page {p} of L2 table {}", t.name);

    let db = open_with(&fs, opts3()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let mut newest: Vec<Option<Vec<u8>>> = vec![None; KEYS as usize];
    let mut isolated_at = None;
    for round in 1..=ROUNDS {
        for half in 0..2u64 {
            // 400 keys spread over the whole range, rewritten.
            let pairs: Vec<_> = (0..400u64)
                .map(|j| {
                    let i = (j * 5 + half + round) % KEYS;
                    (key(i), Some(value(i, round * 2 + half)))
                })
                .collect();
            write_synced(&db, &pairs)
                .unwrap_or_else(|e| panic!("{ctx}: round {round}.{half}: a write failed: {e}"));
            for (k, v) in pairs {
                let i = isolate_util::key_index(&k).expect("a key");
                newest[i as usize] = v;
            }
            db.flush().unwrap_or_else(|e| {
                panic!(
                    "{ctx}: round {round}.{half}: a flush failed (shape {:?}): {e}",
                    db.shape()
                )
            });
        }
        let shape = db.shape();
        assert!(
            shape.tables.first().copied().unwrap_or(0) < 2,
            "{ctx}: round {round}: L0 → L1 did not run: {shape:?}"
        );
        assert!(
            shape.tables.get(1).copied().unwrap_or(0) > 0,
            "{ctx}: round {round}: L1 is empty: {shape:?}"
        );
        assert_eq!(
            shape.tables.get(2).copied(),
            Some(1),
            "{ctx}: round {round}: L2 must keep the bad table as it is: {shape:?}"
        );
        if isolated_at.is_none() && !bad_numbers(&db).is_empty() {
            isolated_at = Some(round);
        }
    }
    assert!(
        isolated_at.is_some(),
        "{ctx}: no L1 → L2 pick isolated the L2 table in {ROUNDS} rounds; shape {:?}",
        db.shape()
    );
    assert_bad(&db, t.meta.number, 2, &ctx);
    assert_eq!(bad_numbers(&db), vec![t.meta.number], "{ctx}");
    assert!(
        db.memory_usage().corrupt_refusals > 0,
        "{ctx}: no refusal counted"
    );
    assert_eq!(
        sim_tables(&fs)
            .iter()
            .filter(|x| x.level == 2)
            .map(|x| x.meta.number)
            .collect::<Vec<_>>(),
        vec![t.meta.number],
        "{ctx}: the manifest's L2"
    );
    for (i, v) in newest.iter().enumerate() {
        if let Some(v) = v {
            let got = db
                .get(&key(i as u64))
                .unwrap_or_else(|e| panic!("{ctx}: get of rewritten key {i}: {e}"));
            assert_eq!(got.as_deref(), Some(&v[..]), "{ctx}: key {i}");
        }
    }
    assert_writable(&db, b"after-levels", &ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}
