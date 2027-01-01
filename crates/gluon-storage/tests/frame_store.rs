//! A store over a reopen, a crash, a checkpoint and a repair.

mod frame_store_util;

use std::path::Path;
use std::sync::Arc;

use frame_store_util::*;
use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Db, IterOptions};

fn check(db: &Db, m: &Model, n: u64) {
    let keys: Vec<_> = (0..2 * n + 2).map(key).collect();
    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let many = db.multi_get(&refs).unwrap();
    for (k, v) in keys.iter().zip(many) {
        assert!(v.as_ref() == m.get(k), "multi_get {k:?}");
        assert!(db.get(k).unwrap().as_ref() == m.get(k), "get {k:?}");
    }
}

#[test]
fn tables_over_each_other_and_a_reopen() {
    for cache in [0, 8 << 20] {
        let s = Store::new(cache);
        let mut m = fill(&s, 0..600, mixed_len);
        s.db.flush().unwrap();
        // Over a part of them, and next to them.
        let s = s.reopen(options(cache));
        m.extend(fill(&s, 400..900, |i| mixed_len(i + 5_000)));
        s.db.delete(&key(10)).unwrap();
        m.remove(&key(10));
        s.db.flush().unwrap();
        check(&s.db, &m, 1_000);
        let s = s.reopen(options(cache));
        check(&s.db, &m, 1_000);
        m.extend(fill(&s, 700..1_000, |_| 50));
        s.db.flush().unwrap();
        assert_eq!(s.db.shape().tables, [3]);
        check(&s.db, &m, 1_000);
    }
}

/// A crash while a flush runs, or right after it: every synced write is there.
#[test]
fn a_crash_after_a_flush() {
    for seed in 0..20 {
        let fs = SimFs::new();
        let mut opts = options(1 << 20);
        opts.sync_writes = true;
        let db = Db::open(Arc::new(fs.clone()), Path::new(DIR), opts.clone()).unwrap();
        let mut m = Model::new();
        for i in 0..60 {
            let v = value(i, mixed_len(i + 100 * seed) % 80_000);
            db.put(&key(2 * i), &v).unwrap();
            m.insert(key(2 * i), v);
            if i == 25 {
                db.flush().unwrap();
            }
        }
        if seed % 3 != 0 {
            db.flush().unwrap();
        }
        let mut rng = SimRng::new(seed);
        let kind = if seed % 2 == 0 {
            CrashKind::PowerLoss
        } else {
            CrashKind::Process
        };
        let after = fs.crash(kind, &mut rng);
        drop(db);
        let db = Db::open(Arc::new(after), Path::new(DIR), opts).unwrap();
        check(&db, &m, 60);
        db.put(b"more", b"1").unwrap();
        db.flush().unwrap();
        check(&db, &m, 60);
    }
}

#[test]
fn merges_a_checkpoint_and_a_repair() {
    let mut opts = options(1 << 20);
    opts.l0_compaction_trigger = 2;
    opts.l0_stop_trigger = 5;
    let s = Store::with(opts);
    let mut m = fill(&s, 0..50, mixed_len);
    // An iterator from before the flush goes on.
    let mut it = s.db.iter(IterOptions::default()).unwrap();
    it.seek_to_first().unwrap();
    s.db.flush().unwrap();
    let mut n = 0;
    while let Some(k) = it.key().map(<[u8]>::to_vec) {
        assert!(*it.value().unwrap() == m[&k][..]);
        n += 1;
        it.next().unwrap();
    }
    assert_eq!(n, 50);
    drop(it);

    assert_eq!(s.db.scan(b"", None, 100).unwrap().len(), 50);
    assert!(s.db.verify().unwrap().is_clean());
    for i in 50..53 {
        m.extend(fill(&s, i..i + 1, mixed_len));
        s.db.flush().unwrap();
    }
    s.db.compact().unwrap();
    assert_eq!(s.db.shape().tables[0], 0);
    assert!(s.db.verify().unwrap().is_clean());
    check(&s.db, &m, 60);
    // A checkpoint copies files, and the copy answers.
    s.db.checkpoint(Path::new("/copy")).unwrap();
    let copy = Db::open(Arc::new(s.fs.clone()), Path::new("/copy"), s.opts.clone()).unwrap();
    check(&copy, &m, 60);
    copy.close().unwrap();
    let s = s.reopen(options(1 << 20));
    for i in 60..64 {
        m.extend(fill(&s, i..i + 1, mixed_len));
        s.db.flush().unwrap();
    }
    assert_eq!(s.db.shape().tables[0], 4);
    s.db.close().unwrap();
    let fs = s.fs.inner.clone();
    let mut o = RepairOptions::default();
    o.open = options(0);
    let r = repair(Arc::new(fs.clone()), Path::new(DIR), &o).unwrap();
    assert!(!r.lost(), "{r:?}");
    let db = Db::open(Arc::new(fs), Path::new(DIR), options(0)).unwrap();
    for (k, v) in &m {
        assert!(
            db.get(k).unwrap().as_ref() == Some(v),
            "{k:?} after the repair"
        );
    }
}
