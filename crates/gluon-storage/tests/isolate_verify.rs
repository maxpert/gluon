//! Slice 059b §4 test 7 (`the design notes`):
//! after `compact_all` isolated an L1 table with one flipped key-page byte,
//! `Db::verify`'s report lists the table in `bad`, and `problems` still
//! holds its `Checksum` (verify lists every bad table it finds, as
//! before). Before any compaction read it, `bad` is empty.

mod audit_util;
mod bg_util;
mod isolate_util;
mod verify_util;

use gluon_storage::verify::ProblemKind;

use isolate_util::is_corruption;
use verify_util::{
    PAGE, fresh, in_page, key_page_near, of, open_rw, rot_in, show, sim_tables, table_where,
};

#[test]
fn verify_lists_the_isolated_table() {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let t = table_where(&ts, "L1+", |t| t.level > 0);
    let p = key_page_near(&t, 0.4);
    let rot = rot_in(&fs, &t.path, in_page(p, 0, PAGE));
    let ctx = format!("test 7: {rot:?}: key page {p} of {} (L{})", t.name, t.level);
    let db = open_rw(&fs);

    let r = db
        .verify()
        .unwrap_or_else(|e| panic!("{ctx}: verify before: {e}"));
    assert!(r.bad.is_empty(), "{ctx}: nothing isolated yet: {:?}", r.bad);

    let e = db
        .compact_all()
        .expect_err(&format!("{ctx}: compact_all must fail"));
    assert!(is_corruption(&e), "{ctx}: {e:?}");

    let r = db
        .verify()
        .unwrap_or_else(|e| panic!("{ctx}: verify after the isolation: {e}"));
    assert_eq!(
        r.bad.len(),
        1,
        "{ctx}: bad must list the isolated table only: {:?}; {}",
        r.bad,
        show(&r)
    );
    assert!(
        r.bad[0].ends_with(&t.name),
        "{ctx}: bad lists {:?}, not {}",
        r.bad,
        t.name
    );
    assert!(
        of(&r, &t.name)
            .iter()
            .any(|x| x.kind == ProblemKind::Checksum),
        "{ctx}: problems lost the table's Checksum; {}",
        show(&r)
    );
    assert!(!r.is_clean(), "{ctx}: {}", show(&r));
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}
