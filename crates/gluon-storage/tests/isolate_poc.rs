//! A corrupt compaction input isolates its table and does not poison the
//! store. One flipped key-page byte in an L1 table makes `compact_all`
//! fail with `Corruption` naming the table, and the store is not poisoned:
//! `put`, a `get` of an unaffected key, `flush` and `close` succeed;
//! `bad_tables()` lists the table; reopening and compacting again isolates
//! it again (`isolate_util::named::poc_compact_all_isolates`).
//!
//! Also: `verify` does not isolate (only a compaction's read does), and a
//! clean store's `compact_all` lists nothing bad.

mod audit_util;
mod bg_util;
mod isolate_util;
mod verify_util;

use isolate_util::named;
use verify_util::{PAGE, fresh, in_page, key_page_near, open_rw, rot_in, sim_tables, table_where};

#[test]
fn poc_compact_all_isolates() {
    named::poc_compact_all_isolates();
}

/// A clean store: `compact_all` succeeds and nothing is bad.
#[test]
fn clean_compact_all_lists_nothing() {
    let fs = fresh();
    let db = open_rw(&fs);
    db.compact_all().expect("compact_all of the clean fixture");
    assert!(db.bad_tables().is_empty(), "{:?}", db.bad_tables());
    assert_eq!(db.memory_usage().corrupt_refusals, 0);
    db.close().expect("close");
}

/// `verify` reports a corrupt table but does not isolate it: only a
/// compaction that reads it as an input does.
#[test]
fn verify_alone_isolates_nothing() {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let t = table_where(&ts, "L1+", |t| t.level > 0);
    let p = key_page_near(&t, 0.4);
    let rot = rot_in(&fs, &t.path, in_page(p, 0, PAGE));
    let db = open_rw(&fs);
    let r = db.verify().expect("verify");
    assert!(!r.is_clean(), "{rot:?}: verify must report the flip");
    assert!(
        db.bad_tables().is_empty() && r.bad.is_empty(),
        "{rot:?}: verify isolated a table: {:?} / {:?}",
        db.bad_tables(),
        r.bad
    );
    assert_eq!(db.memory_usage().corrupt_refusals, 0, "{rot:?}");
    db.close().expect("close");
}
