//! Slice 049c, decision 7: the compaction pointer of a level never picked.
//!
//! Before 049c the per-level pointers were a `Vec<Vec<u8>>` grown with
//! `resize(level + 1, Vec::new())` when a level was first picked, so every
//! shallower level never picked got an *empty* pointer rather than none.
//! The next pick at such a level took the first table with
//! `smallest > ""`, which skips table 0 when its smallest key is the empty
//! key. Since 049c the pointers are `Vec<Option<Bounds>>`: a level never
//! picked holds `None` and picks table 0, as a level with no pointer did.
//!
//! The store (Manual mode, so every step is the test's):
//! 1. L2 holds keys `m…` (a `compact_all` with roomy targets); then L1
//!    gets two tables, T0 = `{"", a1, a2}` (3 entries) and T1 =
//!    `{c1..c4}` (4 entries), and L0 one table T2 = `{d1}`.
//! 2. Reopen (pointers start empty) with targets that leave L1 within its
//!    target and put L2 over its own: the triggered steps compact L2 only,
//!    so L2 gets a pointer and L1 none.
//! 3. `compact` moves T2 into L1, which puts L1 one table over its target:
//!    exactly one L1 table is picked. It must be T0 (L1 then holds
//!    T1 and T2, 5 entries); the old code picked T1 (4 entries left).

use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, Options};

fn dir() -> &'static Path {
    Path::new("/db")
}

fn options(base: u64, mult: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.wal_segment_bytes = 64 << 20;
    o.table_bytes = 1024;
    o.l0_compaction_trigger = 1000;
    o.l0_stop_trigger = 1000;
    o.level_base_bytes = base;
    o.level_multiplier = mult;
    o.sync_writes = false;
    o.block_cache_bytes = 0;
    o.background = Background::Manual;
    o
}

fn at(v: &[u64], l: usize) -> u64 {
    v.get(l).copied().unwrap_or(0)
}

fn tables(db: &Db, l: usize) -> usize {
    db.shape().tables.get(l).copied().unwrap_or(0)
}

#[test]
fn unpicked_level_picks_table_zero_with_empty_smallest() {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    let mut model: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    let put = |db: &Db, model: &mut Vec<(Vec<u8>, Vec<u8>)>, k: &[u8], v: Vec<u8>| {
        db.put(k, &v).expect("put");
        model.push((k.to_vec(), v));
    };

    // 1. Roomy targets: L1 64 KiB, L2 512 KiB.
    let db = Db::open(Arc::clone(&fs), dir(), options(64 << 10, 8)).expect("open");
    for i in 0..120u32 {
        let k = format!("m{i:03}");
        put(&db, &mut model, k.as_bytes(), vec![b'x'; 100]);
    }
    db.compact_all().expect("compact_all");
    let s = db.shape();
    assert_eq!((at(&s.entries, 0), at(&s.entries, 1)), (0, 0), "{s:?}");
    assert!(tables(&db, 2) >= 2, "the m keys fill L2: {s:?}");

    for k in [&b""[..], b"a1", b"a2"] {
        put(&db, &mut model, k, b"t0".to_vec());
    }
    db.flush().expect("flush T0");
    db.compact().expect("compact T0");
    for k in [b"c1", b"c2", b"c3", b"c4"] {
        put(&db, &mut model, k, b"t1".to_vec());
    }
    db.flush().expect("flush T1");
    db.compact().expect("compact T1");
    put(&db, &mut model, b"d1", b"t2".to_vec());
    db.flush().expect("flush T2");
    let s = db.shape();
    assert_eq!(s.tables.get(..2), Some(&[1, 2][..]), "{s:?}");
    assert_eq!(at(&s.entries, 1), 7, "T0 and T1 in L1: {s:?}");
    let (s01, s2, l2) = (at(&s.bytes, 1), at(&s.bytes, 0), at(&s.bytes, 2));
    db.close().expect("close");

    // 2. L1's target holds T0 and T1 but not T2 as well; L2's (2 × base)
    // is below its bytes.
    let base = s01 + s2 - 1;
    assert!(
        l2 > 2 * base,
        "L2 ({l2}) must be over its target ({})",
        2 * base
    );
    let db = Db::open(Arc::clone(&fs), dir(), options(base, 2)).expect("reopen");
    let mut steps = 0;
    while db.run_background_once().expect("background step") {
        steps += 1;
        assert!(steps < 1000, "background steps do not end");
    }
    let s = db.shape();
    assert!(steps > 0, "no L2 step ran: {s:?}");
    assert_eq!(
        s.tables.get(..2),
        Some(&[1, 2][..]),
        "L0, L1 untouched: {s:?}"
    );
    assert_eq!(at(&s.entries, 1), 7, "L1 untouched: {s:?}");

    // 3. T2 into L1, then one L1 pick: table 0 (T0, smallest key "").
    db.compact().expect("compact");
    let s = db.shape();
    assert_eq!(tables(&db, 0), 0, "{s:?}");
    assert_eq!(tables(&db, 1), 2, "exactly one L1 table moved: {s:?}");
    assert_eq!(
        at(&s.entries, 1),
        5,
        "the first L1 pick took T0 (3 entries), leaving T1 and T2: {s:?}"
    );

    for (k, v) in &model {
        assert_eq!(
            db.get(k).expect("get").as_deref(),
            Some(&v[..]),
            "key {k:?}"
        );
    }
    db.close().expect("close");
}
