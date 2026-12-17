//! Slice 059 §3 tests 5 and 6, and §4's "runs as background I/O"
//! (`the design notes`):
//!
//! - **Test 5:** `verify` writes nothing: a hash of every file, the
//!   directory listing and `SimFs`'s count of mutating operations are the
//!   same before and after, on a clean and on a corrupt store, opened
//!   read-write and read-only. (`gluon-fsck`'s half is in
//!   `tests/verify_fsck.rs`.)
//! - **Test 6:** the block cache's entries and usage, per table too, are
//!   unchanged across a `verify` of a store larger than the cache.
//! - **Background I/O:** `verify` reads every table byte as background
//!   I/O through the store's gate, and no foreground table op.

mod audit_util;
mod verify_util;

use gluon_storage::Db;

use verify_util::{
    PAGE, dir, fresh, image, in_page, key, key_page_near, open_ro, open_rw, opts, rot_in, show,
    sim_tables, table_where, verify,
};

/// Test 5: before and after `verify`, on every combination of a clean or
/// corrupt store and a read-write or read-only open.
#[test]
fn verify_writes_nothing() {
    for corrupt in [false, true] {
        for read_only in [false, true] {
            let what = format!("corrupt {corrupt}, read-only {read_only}");
            let fs = fresh();
            if corrupt {
                let ts = sim_tables(&fs);
                let t = table_where(&ts, "L1+", |t| t.level > 0);
                let p = key_page_near(&t, 0.4);
                rot_in(&fs, &t.path, in_page(p, 0, PAGE));
            }
            let db = if read_only {
                open_ro(&fs)
            } else {
                open_rw(&fs)
            };
            let before = image(&fs, dir());
            let ops = fs.mutating_ops();
            let r = verify(&db);
            assert_eq!(
                fs.mutating_ops(),
                ops,
                "{what}: verify made a mutating operation; {}",
                show(&r)
            );
            let after = image(&fs, dir());
            assert_eq!(after.1, before.1, "{what}: the directory listing changed");
            assert_eq!(after.0, before.0, "{what}: a file changed");
        }
    }
}

type CacheState = (u64, u64, u64, Vec<(u64, u64)>);

fn cache_state(db: &Db, numbers: &[u64]) -> CacheState {
    (
        db.cache_entries(),
        db.cache_usage(),
        db.cache_protected_usage(),
        numbers
            .iter()
            .map(|&n| db.cache_usage_of_table(n))
            .collect(),
    )
}

/// Test 6: a warm block cache of 1 MiB over a store several times larger;
/// `verify` (twice) leaves its entries, usage, protected usage and every
/// table's pages unchanged.
#[test]
fn verify_leaves_the_block_cache_untouched() {
    let fs = fresh();
    let db = open_rw(&fs);
    let ts = sim_tables(&fs);
    let total: u64 = ts.iter().map(|t| t.bytes.len() as u64).sum();
    assert!(
        total > 2 * opts().block_cache_bytes,
        "test bug: the store ({total} B) is not larger than the cache"
    );
    for i in (0..6_000).step_by(3) {
        db.get(&key(i)).expect("test: get");
    }
    let numbers: Vec<u64> = ts.iter().map(|t| t.meta.number).collect();
    let before = cache_state(&db, &numbers);
    assert!(before.0 > 0, "test bug: the cache is empty");
    for round in 0..2 {
        let r = verify(&db);
        assert_eq!(
            cache_state(&db, &numbers),
            before,
            "round {round}: the block cache changed; {}",
            show(&r)
        );
    }
}

/// §4 "runs as background I/O": across one `verify`, the gate counts no
/// foreground table op, and at least every table byte as background.
#[test]
fn verify_reads_tables_as_background_io() {
    let fs = fresh();
    let db = open_rw(&fs);
    let ts = sim_tables(&fs);
    let total: u64 = ts.iter().map(|t| t.bytes.len() as u64).sum();
    let s0 = db.io_stats();
    let r = verify(&db);
    let s1 = db.io_stats();
    assert_eq!(
        s1.fg.ops,
        s0.fg.ops,
        "foreground table ops during verify; {}",
        show(&r)
    );
    assert!(
        s1.bg.bytes - s0.bg.bytes >= total,
        "background bytes {} below the tables' {total}; {}",
        s1.bg.bytes - s0.bg.bytes,
        show(&r)
    );
    assert!(
        r.bytes_read >= total,
        "bytes_read {} below the tables' {total}",
        r.bytes_read
    );
}
