//! Slice 059 §3 tests 1, 2 and 8 (`the design notes`):
//! a clean store verifies clean with counts equal to the store's; the POC
//! case (one flipped key page byte) is one `Checksum` problem and leaves the
//! store writable; `lost/` and orphan files are listed, not problems.
//!
//! The fixture is `verify_util`'s (module docs there).

mod audit_util;
mod verify_util;

use std::path::Path;

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::verify::ProblemKind;

use verify_util::{
    PAGE, arc, dir, fixture_report, fresh, in_page, key_page_near, live_segments, open, open_ro,
    open_rw, opts, rot_in, show, sim_tables, state, table_name, table_where, verify, wal_records,
};

fn write_file(fs: &SimFs, path: &Path, bytes: &[u8]) {
    fs.create_dir_all(path.parent().unwrap())
        .expect("test: create_dir_all");
    let mut f = fs.create(path).expect("test: create");
    f.append(bytes).expect("test: append");
    f.sync().expect("test: sync");
    drop(f);
    fs.sync_dir(path.parent().unwrap()).expect("test: sync_dir");
}

/// The fixture holds every region the slice's tests need (a guard on the
/// fixture, not on `verify`).
#[test]
fn fixture_has_every_region() {
    let fs = fresh();
    let db = open_rw(&fs);
    fixture_report(&fs, &db);
}

/// Test 1: a store with L0 and L1+ tables, value and run pages, range
/// deletes in the memtable and in tables, and a live WAL verifies clean,
/// read-write and read-only, and its counts are the store's.
#[test]
fn clean_store_is_clean_and_counts_match() {
    for read_only in [false, true] {
        let what = if read_only { "read-only" } else { "read-write" };
        let fs = fresh();
        let db = if read_only {
            open_ro(&fs)
        } else {
            open_rw(&fs)
        };
        let ts = sim_tables(&fs);
        let segs = live_segments(&arc(&fs), dir());
        let r = verify(&db);
        assert!(
            r.is_clean() && r.problems.is_empty() && r.problems_total == 0,
            "{what}: a clean store is not clean; {}",
            show(&r)
        );
        let shape_tables: usize = db.shape().tables.iter().sum();
        assert_eq!(r.tables, ts.len() as u64, "{what}: tables; {}", show(&r));
        assert_eq!(r.tables, shape_tables as u64, "{what}: tables vs shape");
        let pages: u64 = ts.iter().map(|t| u64::from(t.pages())).sum();
        assert_eq!(
            r.pages,
            pages,
            "{what}: every page of every table; {}",
            show(&r)
        );
        let table_bytes: u64 = ts.iter().map(|t| t.bytes.len() as u64).sum();
        assert!(
            r.bytes_read >= table_bytes,
            "{what}: bytes_read {} below the tables' {table_bytes}; {}",
            r.bytes_read,
            show(&r)
        );
        assert_eq!(
            r.wal_segments,
            segs.len() as u64,
            "{what}: live segments {:?}; {}",
            segs.iter().map(|(n, b)| (n, b.len())).collect::<Vec<_>>(),
            show(&r)
        );
        let records: usize = segs.iter().map(|(_, b)| wal_records(b).len()).sum();
        assert!(records > 0, "test bug: no WAL record");
        assert_eq!(
            r.wal_records,
            records as u64,
            "{what}: WAL records; {}",
            show(&r)
        );
        assert!(r.lost.is_empty(), "{what}: lost {:?}", r.lost);
        assert!(r.orphans.is_empty(), "{what}: orphans {:?}", r.orphans);
    }
}

/// Test 1, edge: an empty store (nothing written) verifies clean.
#[test]
fn empty_store_is_clean() {
    let fs = SimFs::new();
    let db = open(&fs, opts()).expect("open an empty store");
    let r = verify(&db);
    assert!(r.is_clean(), "{}", show(&r));
    assert_eq!(
        (r.tables, r.pages, r.wal_records),
        (0, 0, 0),
        "{}",
        show(&r)
    );
}

/// Test 2, the POC case: one flipped byte of one key page near 40% of an
/// L1 table, at rest before open. Open succeeds; `verify` reports exactly
/// one problem, `Checksum`, that table, an offset in the flipped page; the
/// store is not poisoned: a write and `close` succeed, and a reopen sees
/// the write and the same one problem.
#[test]
fn poc_one_flipped_key_page_byte() {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let t = table_where(&ts, "L1+", |t| t.level > 0);
    let p = key_page_near(&t, 0.4);
    let page = in_page(p, 0, PAGE);
    let rot = rot_in(&fs, &t.path, page.clone());
    let ctx = format!("{rot:?}: key page {p} of {} (L{})", t.name, t.level);
    let db = open(&fs, opts()).unwrap_or_else(|e| panic!("{ctx}: open must succeed: {e}"));
    let r = verify(&db);
    assert_eq!(r.problems_total, 1, "{ctx}: one problem; {}", show(&r));
    assert_eq!(
        r.problems.len(),
        1,
        "{ctx}: one problem listed; {}",
        show(&r)
    );
    let pr = &r.problems[0];
    assert_eq!(pr.kind, ProblemKind::Checksum, "{ctx}: {}", show(&r));
    assert!(pr.file.ends_with(&t.name), "{ctx}: file {}", pr.file);
    assert!(
        pr.offset.is_some_and(|o| page.contains(&o)),
        "{ctx}: offset {:?} outside the page {page:?}",
        pr.offset
    );
    assert!(!r.is_clean(), "{ctx}: is_clean() with a problem");

    db.put(b"after-verify", b"v")
        .unwrap_or_else(|e| panic!("{ctx}: the store is poisoned after verify: {e}"));
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: close fails after verify: {e}"));
    let db = open_rw(&fs);
    assert_eq!(
        db.get(b"after-verify").unwrap().as_deref(),
        Some(&b"v"[..]),
        "{ctx}: the write after verify"
    );
    let r = verify(&db);
    assert_eq!(r.problems_total, 1, "{ctx}: after reopen; {}", show(&r));
}

/// Test 8: the names in `lost/` (moved there by open, or put there by
/// hand) are listed in `lost`; a table-named and a WAL-named file that
/// neither the version nor the live chain names are listed in `orphans`;
/// neither is a problem, and no live file is listed.
#[test]
fn lost_and_orphans_are_listed_not_problems() {
    let fs = fresh();
    let a = arc(&fs);
    let st = state(&a, dir());
    let ts = sim_tables(&fs);
    // An unreferenced table at open: a read-write open moves it to lost/.
    write_file(
        &fs,
        &dir().join(table_name(st.next_file + 10)),
        &ts[0].bytes,
    );
    let db = open_rw(&fs);
    let moved = db.lost_files();
    assert!(!moved.is_empty(), "test bug: open moved nothing to lost/");
    // While the store is open: a name put in lost/ by hand, an orphan
    // table, and a WAL-named file below the chain's floor.
    let by_hand = "00000000000000ff.log".to_owned();
    write_file(&fs, &dir().join("lost").join(&by_hand), b"lost bytes");
    let orphan_table = table_name(st.next_file + 1_000);
    write_file(&fs, &dir().join(&orphan_table), &ts[1].bytes);
    let floor = state(&a, dir()).log_number;
    assert!(floor >= 2, "test bug: WAL floor {floor}");
    let orphan_wal = format!("{:016x}.log", floor - 1);
    let wal_path = dir().join("wal").join(&orphan_wal);
    assert!(!fs.exists(&wal_path), "test bug: {orphan_wal} exists");
    write_file(&fs, &wal_path, &[0u8; 64]);

    let r = verify(&db);
    for n in moved.iter().chain([&by_hand]) {
        assert!(
            r.lost.iter().any(|x| x.ends_with(n.as_str())),
            "lost/{n} not in lost; {}",
            show(&r)
        );
    }
    for n in [&orphan_table, &orphan_wal] {
        assert!(
            r.orphans.iter().any(|x| x.ends_with(n.as_str())),
            "{n} not in orphans; {}",
            show(&r)
        );
    }
    for t in &ts {
        assert!(
            !r.orphans.iter().any(|x| x.ends_with(&t.name)),
            "live table {} listed as an orphan; {}",
            t.name,
            show(&r)
        );
    }
    for (n, _) in live_segments(&a, dir()) {
        assert!(
            !r.orphans.iter().any(|x| x.ends_with(&n)),
            "live segment {n} listed as an orphan; {}",
            show(&r)
        );
    }
    assert!(
        r.is_clean(),
        "lost and orphan files are not problems; {}",
        show(&r)
    );
}
