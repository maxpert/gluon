//! Slice 032, red test 1 and the `Options` defaults: a write that runs out
//! of space fails with `Error::NoSpace`, the store poisons, and `close`
//! reports `NoSpace` (DUR-5).

mod audit_util;
mod full_disk_util;

use full_disk_util::*;
use gluon_storage::fs::SimFs;
use gluon_storage::{Error, Options};

fn show(r: &Result<impl std::fmt::Debug, Error>) -> String {
    format!("{r:?}")
}

/// Red test 1: `set_capacity` just above the current use, then synced puts
/// until one fails. It fails with `NoSpace` (an `io::Error` of kind
/// `StorageFull` inside); every later write, synced or not, is `Poisoned`;
/// `close` returns `NoSpace`. Reads keep working and show every
/// acknowledged write.
#[test]
fn a_write_on_a_full_disk_fails_with_no_space_then_poisons() {
    let fs = SimFs::new();
    let db = open(&fs, opts(R)).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 50, 100);
    fill_disk(&fs, 1 << 20, 2 << 10);
    let (failed, e) = put_until_full(&db, &mut m, "b", 10_000);
    assert!(
        fs.full_rejections() > 0,
        "fixture: the write failed without running out of space: {e}"
    );
    assert!(
        is_no_space(&e),
        "a synced put that ran out of space must fail with Error::NoSpace(StorageFull), got {e:?}"
    );

    let mut b = gluon_storage::WriteBatch::new();
    b.put(b"later", b"x");
    for sync in [false, true] {
        let r = db.write(&b, sync);
        assert!(
            matches!(r, Err(Error::Poisoned)),
            "write (sync={sync}) after NoSpace: want Poisoned, got {}",
            show(&r)
        );
    }
    let r = db.put(b"later", b"x");
    assert!(matches!(r, Err(Error::Poisoned)), "put: {}", show(&r));
    let r = db.delete(b"later");
    assert!(matches!(r, Err(Error::Poisoned)), "delete: {}", show(&r));

    check_acked(&db, &m, Some(&failed)).unwrap_or_else(|e| panic!("reads after NoSpace: {e}"));

    let r = db.close();
    assert!(
        matches!(&r, Err(e) if is_no_space(e)),
        "close of a store that ran out of space must return NoSpace, got {r:?}"
    );
}

/// Test 1 without a reserve, and with the disk filled before the open: the
/// error is `NoSpace` whatever `reserve_bytes` is.
#[test]
fn a_write_on_a_full_disk_fails_with_no_space_without_a_reserve() {
    let fs = SimFs::new();
    let db = open(&fs, opts(0)).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "a", 10, 100);
    fill_disk(&fs, 64 << 10, 700);
    let (_failed, e) = put_until_full(&db, &mut m, "b", 10_000);
    assert!(
        is_no_space(&e),
        "want Error::NoSpace(StorageFull), got {e:?}"
    );
    let r = db.close();
    assert!(
        matches!(&r, Err(e) if is_no_space(e)),
        "close must return NoSpace, got {r:?}"
    );
}

/// A flush that runs out of space returns `NoSpace` too ("a write, flush or
/// compaction that hits ENOSPC").
#[test]
fn a_flush_on_a_full_disk_fails_with_no_space() {
    let fs = SimFs::new();
    let db = open(&fs, opts(R)).unwrap();
    let mut m = Model::new();
    // 20 KiB in the memtable: its table cannot fit in 1 KiB.
    put_acked(&db, &mut m, "a", 100, 200);
    fill_disk(&fs, 1 << 20, 1 << 10);
    let r = db.flush();
    assert!(fs.full_rejections() > 0, "fixture: the flush found space");
    assert!(
        matches!(&r, Err(e) if is_no_space(e)),
        "a flush that ran out of space must fail with NoSpace, got {r:?}"
    );
    let r = db.put(b"later", b"x");
    assert!(matches!(r, Err(Error::Poisoned)), "put after: {}", show(&r));
    check_acked(&db, &m, None).unwrap();
    let r = db.close();
    assert!(
        matches!(&r, Err(e) if is_no_space(e)),
        "close must return NoSpace, got {r:?}"
    );
}

/// The defaults (maintainer ruling 1): `reserve_bytes` is `None`, which
/// open turns into `2 × wal_segment_bytes + 2 × memtable_bytes` of the
/// options it is given; `read_only` is false.
#[test]
fn option_defaults() {
    let o = Options::legacy_runs();
    assert_eq!(o.reserve_bytes, None, "reserve_bytes defaults to None");
    assert!(!o.read_only);
}

/// Ruling 1: with `reserve_bytes = None`, open creates `RESERVE` of the
/// formula for the options it was given (two sizes, so it is computed, not
/// fixed).
#[test]
fn default_reserve_is_the_formula_of_the_options_at_open() {
    for (mem, wal) in [(64u64 << 10, 64u64 << 10), (8 << 10, 100 << 10)] {
        let mut o = opts(0);
        o.reserve_bytes = None;
        o.memtable_bytes = mem as usize;
        o.wal_segment_bytes = wal;
        let want = 2 * wal + 2 * mem;
        assert_eq!(reserve_of(&o), want);
        let fs = SimFs::new();
        let db = open(&fs, o.clone()).unwrap();
        reserve_is_full_size(&fs, want).unwrap_or_else(|e| {
            panic!("memtable_bytes {mem}, wal_segment_bytes {wal}: default reserve: {e}")
        });
        db.close().unwrap();
    }
}

/// `NoSpace` and `ReadOnly` display as themselves, and `NoSpace` keeps its
/// `io::Error` as its source.
#[test]
fn new_errors_display_and_source() {
    use std::error::Error as _;
    let e = Error::NoSpace(std::io::Error::new(
        std::io::ErrorKind::StorageFull,
        "disk full",
    ));
    assert!(e.to_string().contains("disk full"), "{e}");
    assert!(e.source().is_some());
    assert!(!Error::ReadOnly.to_string().is_empty());
}
