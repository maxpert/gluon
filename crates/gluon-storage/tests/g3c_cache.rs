//! Flushes and compactions leave the block cache alone; a scan fills it, and the same
//! scan again reads nothing.
//!
//! What a cold and a warm `get` read, unpack and keep is in `frame_get.rs`, what a
//! cached row takes and what a hit allocates in `frame_memory_read.rs`, the capacity
//! in `g4_full.rs`, and that no damaged page is cached in `g5_corruption.rs`.

mod g3c_util;

use std::sync::Arc;

use g3c_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Options};

#[test]
fn flush_and_compaction_do_not_fill_and_a_cached_scan_reads_nothing() {
    let io = IoFs::over(Arc::new(SimFs::new()));
    let mut o = Options::plain();
    o.memtable_bytes = 16 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.block_cache_bytes = 64 << 20;
    o.background = Background::Inline;
    let db = Db::open(io.arc(), dir(), o).expect("open");
    let mut m = Model::new();
    for round in 0..3u64 {
        for i in 0..300u64 {
            let k = format!("k{i:04}").into_bytes();
            let v = value(&k, round, [100, 600, 2_000, 0][((i + round) % 4) as usize]);
            db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        db.flush().unwrap();
    }
    db.compact().unwrap();
    db.check_table_cache().unwrap();
    assert_eq!(
        (db.cache_entries(), db.cache_usage()),
        (0, 0),
        "flush and compaction filled the cache"
    );
    let before = io.reads();
    check_scan(&db, &m, b"", None, m.len(), "first scan");
    let first = io.reads();
    assert!(first > before, "the first scan read nothing");
    let kept = db.cache_entries();
    assert!(kept > 0, "a scan filled nothing");
    check_scan(&db, &m, b"", None, m.len(), "second scan");
    assert_eq!(
        (io.reads(), db.cache_entries()),
        (first, kept),
        "(reads, entries) after a scan of cached rows"
    );
}
