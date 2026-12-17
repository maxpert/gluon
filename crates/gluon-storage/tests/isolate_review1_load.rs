//! Slice 059b review 1, weak tests (`the design notes`
//! §9): a failed table **load** inside the merge isolates the right table.
//!
//! A deeper level's inputs share one level source, which loads each table
//! through the table cache only when the merge reaches it (slice 029). A
//! table with no range-delete section is not loaded before the merge
//! (`lists_of` reads its list only if the manifest says it has one, and
//! the skip is decided from manifest fields). So a table whose footer is
//! damaged fails in the middle of the merge, in `LevelIter::open`, before
//! the level moves on to it: the step's `Fault` must name the table the
//! level was loading (`Source::fault`'s `!live → next` branch), not the
//! one it had finished reading.
//!
//! The store (`isolate_review1_util`): [`KEYS`] keys in 5+ L1 tables, none
//! with range deletes, and one small L0 table. The **third** L1 table's
//! footer rots one bit under the open store, and the table cache is
//! out of the table cache (`metadata_limit` 1: no L1 table is pinned, and
//! `Db::empty_table_cache` unloads any left; a loaded table never reads
//! its footer again), so the next load of the table reads the rotted
//! footer. `compact_all`'s
//! L0 step takes every L1 table as one level source; it reads the first
//! two, then fails loading the third. The error names the third table
//! (`{n:016x}`); `bad_tables()` lists exactly it, at L1; no output of the
//! job remains; the store is not poisoned; keys of the other tables read
//! back; and a second `compact_all` is refused naming the same table.

mod audit_util;
mod bg_util;
mod isolate_review1_util;
mod isolate_util;
mod verify_util;

use gluon_storage::db::Background;

use isolate_review1_util::{KEYS, fresh, index_range, l0, l1_tables, opts, round_value, value};
use isolate_util::{
    assert_bad, assert_no_stray_tables, assert_writable, bad_numbers, is_corruption, names_table,
    open_with, write_synced,
};
use verify_util::{in_page, key, rot_in};

#[test]
fn failed_load_in_the_merge_isolates_the_loading_table() {
    let fs = fresh();
    let ts = l1_tables(&fs);
    assert!(ts.len() >= 5, "test bug: {} L1 tables", ts.len());
    let t = ts[2].clone();
    assert!(
        ts.iter().all(|x| x.footer.rd.is_none()),
        "test bug: an L1 table has a range-delete section (it would be loaded before the merge)"
    );
    let mut o = opts(Background::Inline);
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    // No table metadata pinned (a pinned table never unloads), as
    // `rdel_fmt_util::store::shell_opts`.
    o.metadata_limit = Some(1);
    let db = open_with(&fs, o).unwrap_or_else(|e| panic!("open: {e}"));
    // One L0 table, so compact_all's first step is L0 with every L1 table.
    let pairs: Vec<_> = (0..20u64)
        .map(|j| (key(j * 7), Some(round_value(j * 7, 1))))
        .collect();
    write_synced(&db, &pairs).unwrap_or_else(|e| panic!("write: {e}"));
    db.flush().unwrap_or_else(|e| panic!("flush: {e}"));
    assert_eq!(l0(&db), 1, "test bug: one L0 table: {:?}", db.shape());

    let fp = t.footer_page();
    let rot = rot_in(&fs, &t.path, in_page(fp, 0, 0xFE8));
    // Every L1 table's metadata out of the cache (with `metadata_limit` 1
    // the loads at open were shells, evicted at once): the merge loads
    // each again, reading its footer. Only L0's one table stays (pinned).
    db.empty_table_cache();
    let stats = db.table_cache_stats();
    let (lo, hi) = index_range(&t);
    let ctx = format!(
        "{rot:?}: the footer (page {fp}) of the third L1 table {} (keys {lo}..={hi}); \
         the tables before it: {} and {}",
        t.name, ts[0].name, ts[1].name
    );
    assert!(
        stats.shells == 0 && stats.full <= 1,
        "test bug: {ctx}: an L1 table is still loaded: {stats:?}"
    );

    let e = db.compact_all().expect_err(&format!(
        "{ctx}: compact_all over a table that fails to load must fail"
    ));
    assert!(is_corruption(&e), "{ctx}: want Corruption, got {e:?}");
    let msg = e.to_string();
    for other in ts.iter().filter(|x| x.meta.number != t.meta.number) {
        assert!(
            !names_table(&msg, other.meta.number),
            "{ctx}: the error names {} (the table the level had read, or another), not the \
             one it was loading: {msg}",
            other.name
        );
    }
    assert!(
        names_table(&msg, t.meta.number),
        "{ctx}: the error does not name {}: {msg}",
        t.name
    );
    assert_eq!(
        bad_numbers(&db),
        vec![t.meta.number],
        "{ctx}: only the table that failed to load is bad: {:?}",
        db.bad_tables()
    );
    assert_bad(&db, t.meta.number, 1, &ctx);
    assert_no_stray_tables(&fs, &ctx);
    assert_writable(&db, b"after-load-failure", &ctx);

    // Keys of the other L1 tables read back (gets load their tables).
    for x in ts.iter().filter(|x| x.meta.number != t.meta.number) {
        let (a, b) = index_range(x);
        for i in [a, (a + b) / 2, b] {
            assert!(i < KEYS, "test bug");
            let want = if i % 7 == 0 && i / 7 < 20 {
                round_value(i, 1)
            } else {
                value(i)
            };
            let got = db
                .get(&key(i))
                .unwrap_or_else(|e| panic!("{ctx}: get of key {i} in {}: {e}", x.name));
            assert_eq!(got, Some(want), "{ctx}: key {i} in {}", x.name);
        }
    }

    // Refused again, naming the same table, without poisoning.
    let e = db
        .compact_all()
        .expect_err(&format!("{ctx}: a second compact_all must be refused"));
    assert!(is_corruption(&e), "{ctx}: second compact_all: {e:?}");
    assert!(
        names_table(&e.to_string(), t.meta.number),
        "{ctx}: the second refusal does not name {}: {e}",
        t.name
    );
    assert_writable(&db, b"after-second-refusal", &ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}
