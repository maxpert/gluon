//! Slice 032, the read-only open: red tests 3 (a full disk with no
//! reserve) and 6 (read-only refusals), the replay bound of a read-only
//! open, and canaries for the zero-mutation check.
//!
//! The zero-mutation check ([`Untouched`]) turns on counted directory
//! creation, then compares the mutating-op count, every file's bytes and
//! every entry (files and directories) under `/` before and after.

mod audit_util;
mod full_disk_util;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use full_disk_util::*;
use gluon_storage::fs::{Fs, SimFs, StdFs};
use gluon_storage::{Db, Error, Options, WriteBatch};

/// A closed store holding acknowledged data in tables and in the WAL.
fn store(o: &Options) -> (SimFs, Model) {
    let fs = SimFs::new();
    let db = open(&fs, o.clone()).unwrap();
    let mut m = Model::new();
    put_acked(&db, &mut m, "t", 150, 100);
    db.flush().unwrap();
    put_acked(&db, &mut m, "w", 80, 100);
    let mut b = WriteBatch::new();
    b.delete(&key("t", 3));
    db.write(&b, true).unwrap();
    m.remove(&key("t", 3));
    db.close().unwrap();
    (fs, m)
}

/// Opens read-only, checking that the open, `f` and `close` change
/// nothing; returns `f`'s result.
fn ro_session<T>(fs: &SimFs, o: &Options, f: impl FnOnce(&Db) -> T) -> T {
    let r = without_mutation(fs, |fs| {
        let db = open(fs, read_only(o.clone()))
            .unwrap_or_else(|e| panic!("the read-only open must succeed: {e:?}"));
        let t = f(&db);
        let c = db.close();
        (t, c)
    });
    match r {
        Ok((t, c)) => {
            c.unwrap_or_else(|e| panic!("close of a read-only store: {e:?}"));
            t
        }
        Err((_, why)) => panic!("a read-only open must not write anything; it did: {why}"),
    }
}

// ---------------------------------------------------------------------------
// Test 3

/// Red test 3: a full disk and `reserve_bytes = 0`. A read-write open
/// fails with `NoSpace` and leaves the file list as it was; a read-only
/// open then succeeds, serves every acknowledged key, and performs zero
/// mutating ops.
#[test]
fn full_disk_without_a_reserve() {
    let o = opts(0);
    let (fs, m) = store(&o);
    fill_disk(&fs, 1 << 20, 0);
    let before = paths(&fs, Path::new("/"));
    let r = open(&fs, o.clone());
    assert!(fs.full_rejections() > 0, "fixture: the open found space");
    assert!(
        matches!(&r, Err(e) if is_no_space(e)),
        "a read-write open on a full disk with no reserve must fail with NoSpace, got {:?}",
        r.as_ref().err()
    );
    drop(r);
    let after = paths(&fs, Path::new("/"));
    assert_eq!(
        after, before,
        "the failed open must delete and move nothing, and remove the partial files it \
         created itself, such as the .seal (ruling 4): file list before and after"
    );

    ro_session(&fs, &o, |db| {
        check_acked(db, &m, None).unwrap_or_else(|e| panic!("read-only open: {e}"));
    });
    // Also after a power loss of the full disk.
    let img = fs.crash(
        gluon_storage::fs::CrashKind::PowerLoss,
        &mut gluon_storage::fs::SimRng::new(3),
    );
    ro_session(&img, &o, |db| {
        check_acked(db, &m, None)
            .unwrap_or_else(|e| panic!("read-only open after a power loss: {e}"));
    });
}

/// Test 3, read-only half, on a store whose disk filled while it ran (a
/// failed write in the WAL tail): every acknowledged key, whatever the
/// reserve setting.
#[test]
fn read_only_open_serves_a_store_that_ran_out_of_space() {
    for reserve in [0, R] {
        let o = opts(reserve);
        let fs = SimFs::new();
        let db = open(&fs, o.clone()).unwrap();
        let mut m = Model::new();
        put_acked(&db, &mut m, "a", 100, 100);
        fill_disk(&fs, 1 << 20, 1 << 10);
        let (failed, _) = put_until_full(&db, &mut m, "b", 10_000);
        drop(db);
        ro_session(&fs, &o, |db| {
            check_acked(db, &m, Some(&failed))
                .unwrap_or_else(|e| panic!("reserve {reserve}: read-only open: {e}"));
        });
    }
}

// ---------------------------------------------------------------------------
// Test 6

fn read_only_err(what: &str, r: Result<impl std::fmt::Debug, Error>) {
    assert!(
        matches!(r, Err(Error::ReadOnly)),
        "{what} on a read-only store must return Error::ReadOnly, got {r:?}"
    );
}

/// Red test 6: on a read-only store, `write`, `put`, `delete`, `flush`,
/// `compact_all` and `sync_wal` return `ReadOnly`; `get`, iterators
/// (`scan`, `multi_get`), snapshots and `close` work; the store lock still
/// excludes a read-write open. Nothing is written, whatever is called
/// (`compact` and `run_background_once` included, whose result the spec
/// leaves open).
#[test]
fn read_only_refuses_writes_and_serves_reads() {
    let o = opts(R);
    let (fs, m) = store(&o);
    ro_session(&fs, &o, |db| {
        let mut b = WriteBatch::new();
        b.put(b"new", b"x");
        read_only_err("write (sync)", db.write(&b, true));
        read_only_err("write (no sync)", db.write(&b, false));
        read_only_err("put", db.put(b"new", b"x"));
        read_only_err("delete", db.delete(&key("t", 1)));
        read_only_err("flush", db.flush());
        read_only_err("compact_all", db.compact_all());
        read_only_err("sync_wal", db.sync_wal());
        let _ = db.compact();
        let _ = db.run_background_once();

        check_acked(db, &m, None).unwrap();
        let keys: Vec<Vec<u8>> = vec![key("t", 0), key("t", 3), key("w", 79), b"nope".to_vec()];
        let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
        let want: Vec<_> = keys.iter().map(|k| m.get(k).cloned()).collect();
        assert_eq!(db.multi_get(&refs).unwrap(), want, "multi_get");
        let lo = key("t", 100);
        let hi = key("w", 10);
        let got = db.scan(&lo, Some(&hi), usize::MAX).unwrap();
        let want: Vec<_> = m
            .range(lo.clone()..hi.clone())
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert_eq!(got, want, "bounded scan");
        let snap = db.snapshot();
        assert_eq!(
            db.get_at(&snap, &key("w", 5)).unwrap(),
            m.get(&key("w", 5)).cloned()
        );
        assert_eq!(
            db.scan_at(&snap, b"", None, usize::MAX).unwrap().len(),
            m.len(),
            "scan_at"
        );
        drop(snap);
    });

    // The lock: a read-write open is refused while a read-only one holds
    // the store (outside the zero-mutation check: the refused open may sync
    // directories before it reaches the lock).
    let ro = open(&fs, read_only(o.clone())).unwrap();
    let r = open(&fs, o.clone());
    assert!(
        matches!(r, Err(Error::Busy(_))),
        "a read-write open beside a read-only one must be Busy, got {:?}",
        r.as_ref().err()
    );
    drop(r);
    check_acked(&ro, &m, None).unwrap();
    ro.close().unwrap();
    // Closed: the lock is free again.
    let db = open(&fs, o.clone()).unwrap();
    check_acked(&db, &m, None).unwrap();
}

/// Red test 6: a missing store is an error, never "create": no directory,
/// an empty directory, or one with only an empty `wal/`. Nothing is
/// created.
#[test]
fn read_only_open_of_a_missing_store_is_an_error() {
    type Setup = fn(&SimFs);
    let cases: [(&str, Setup); 3] = [
        ("no directory", |_| {}),
        ("empty directory", |fs| {
            fs.create_dir_all(dir()).unwrap();
        }),
        ("only wal/", |fs| {
            fs.create_dir_all(&dir().join("wal")).unwrap();
        }),
    ];
    for (what, setup) in cases {
        let fs = SimFs::new();
        fs.create_dir_all(Path::new("/")).unwrap();
        setup(&fs);
        let r = without_mutation(&fs, |fs| open(fs, read_only(opts(0))).map(|_| ()));
        match r {
            Ok(Err(_)) => {}
            Ok(Ok(())) => panic!("{what}: a read-only open of a missing store must fail"),
            Err((res, why)) => panic!(
                "{what}: a read-only open of a missing store must fail and write nothing; \
                 it returned {res:?} and wrote: {why}"
            ),
        }
        assert_eq!(
            fs.exists(dir()),
            what != "no directory",
            "{what}: the directory was created or removed"
        );
    }
}

/// Read-only options whose replay bound, the memtables share plus the
/// metadata share's unused bytes (`memtables_headroom`, ruling 3), is at
/// most `memtables share + 16 MiB`: the block cache takes every byte of the
/// budget but the memtables share, the background reserve and the 16 MiB
/// metadata floor. Returns the options and that upper bound.
fn tight_read_only_opts() -> (Options, u64) {
    use gluon_storage::budget::{MIN_MEMORY_BUDGET, MIN_METADATA_BYTES, background_reserve};
    let mut o = read_only(opts(0));
    o.memtable_bytes = 64 << 10;
    o.max_imms = 2;
    o.memory_budget = MIN_MEMORY_BUDGET;
    let share = (64 << 10) * 3;
    o.block_cache_bytes = MIN_MEMORY_BUDGET
        - share
        - background_reserve(&o)
        - gluon_storage::budget::decoder_pool_bytes(&o)
        - MIN_METADATA_BYTES;
    (o, share + MIN_METADATA_BYTES)
}

/// A closed store whose WAL alone holds `n` writes of 1000-byte values,
/// none flushed; returns it and the WAL's size.
fn wal_only_store(n: u64) -> (SimFs, u64) {
    let mut big = opts(0);
    big.memtable_bytes = 64 << 20;
    big.wal_segment_bytes = 4 << 20;
    let fs = SimFs::new();
    let db = open(&fs, big).unwrap();
    for i in 0..n {
        db.write(&batch(&key("r", i), &value("r", i, 1000)), false)
            .unwrap();
    }
    assert_eq!(
        db.shape().tables.iter().sum::<usize>(),
        0,
        "fixture: nothing flushed"
    );
    db.close().unwrap();
    let wal: u64 = tree(&fs, &dir().join("wal"))
        .values()
        .map(|b| b.len() as u64)
        .sum();
    (fs, wal)
}

/// Read-only lifetime (ruling 3): the replay must fit what a read-write
/// replay may hold before it flushes, the memtables share plus the
/// metadata share's unused bytes, or open fails with `InvalidArgument`
/// naming `memtable_bytes` (a read-only open cannot flush). A WAL of about
/// 25 MiB against a bound of at most 16.2 MiB is refused, and nothing is
/// written.
#[test]
fn read_only_replay_over_the_memtables_headroom_is_invalid_argument() {
    let (o, bound) = tight_read_only_opts();
    let (fs, wal) = wal_only_store(24_000);
    assert!(
        wal > bound + (4 << 20),
        "fixture: WAL {wal} B, bound {bound} B"
    );
    let r = without_mutation(&fs, |fs| open(fs, o).map(|_| ()));
    match r {
        Ok(Err(Error::InvalidArgument(msg))) => assert!(
            msg.contains("memtable_bytes"),
            "the error must name memtable_bytes: {msg}"
        ),
        Ok(other) => panic!(
            "a read-only replay over the memtables headroom must be InvalidArgument, got \
             {other:?}"
        ),
        Err((res, why)) => panic!(
            "a read-only replay over the memtables headroom must be InvalidArgument and write \
             nothing; it returned {res:?} and wrote: {why}"
        ),
    }
}

/// Ruling 3, the other side: a replay well within the headroom (about
/// 4.4 MiB of entries, a 4 MiB segment held at a time) opens read-only
/// under the same options, writing nothing, although it is far over the
/// memtables share alone (192 KiB).
#[test]
fn read_only_replay_within_the_memtables_headroom_opens() {
    let (o, _bound) = tight_read_only_opts();
    let (fs, _) = wal_only_store(4_000);
    let r = without_mutation(&fs, |fs| {
        let db = open(fs, o.clone())?;
        let n = visible(&db)?.len();
        db.close()?;
        Ok::<usize, Error>(n)
    });
    match r {
        Ok(Ok(n)) => assert_eq!(n, 4_000),
        Ok(Err(e)) => panic!("a read-only replay within the headroom must open: {e:?}"),
        Err((res, why)) => {
            panic!("a read-only open must write nothing; it returned {res:?} and wrote: {why}")
        }
    }
}

// ---------------------------------------------------------------------------
// Ruling 5: a read-only open never creates LOCK (StdFs)

/// Every file under `root` with its bytes, by `std::fs`.
fn std_tree(root: &Path) -> std::collections::BTreeMap<PathBuf, Vec<u8>> {
    let mut out = std::collections::BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                out.insert(p.clone(), Vec::new());
                stack.push(p);
            } else {
                out.insert(p.clone(), std::fs::read(&p).unwrap_or_default());
            }
        }
    }
    out
}

/// Ruling 5: on `StdFs`, a read-only open of a store whose `LOCK` file is
/// missing fails with `InvalidArgument` (it opens `LOCK` without creating
/// it) and creates nothing.
#[test]
fn read_only_open_without_a_lock_file_fails_and_creates_nothing() {
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "gluon-full_disk_read_only-lock-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let store = base.join("db");
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    let db = Db::open(Arc::clone(&fs), &store, opts(0)).unwrap();
    db.write(&batch(b"k", b"v"), true).unwrap();
    db.close().unwrap();
    let lock = store.join("LOCK");
    assert!(lock.exists(), "fixture: a read-write open leaves LOCK");
    std::fs::remove_file(&lock).unwrap();
    let before = std_tree(&base);
    let r = Db::open(Arc::clone(&fs), &store, read_only(opts(0))).map(|_| ());
    let after = std_tree(&base);
    let _ = std::fs::remove_dir_all(&base);
    match &r {
        Err(Error::InvalidArgument(msg)) => {
            assert!(msg.contains("LOCK"), "the error must name LOCK: {msg}")
        }
        other => panic!(
            "a read-only open with no LOCK file must fail with InvalidArgument, got {other:?}"
        ),
    }
    assert_eq!(
        after.keys().collect::<Vec<_>>(),
        before.keys().collect::<Vec<_>>(),
        "the read-only open created or removed files"
    );
    assert!(after == before, "the read-only open changed a file");
}

// ---------------------------------------------------------------------------
// Canaries: the zero-mutation check catches a planted write

fn canary(what: &str, plant: impl FnOnce(&SimFs)) {
    let (fs, _) = store(&opts(0));
    let r = without_mutation(&fs, plant);
    assert!(r.is_err(), "the zero-mutation check missed: {what}");
}

#[test]
fn canary_zero_mutation_check_catches_planted_writes() {
    canary("a one-byte write", |fs| {
        let mut f = fs.create(&dir().join("x")).unwrap();
        f.append(b"!").unwrap();
        f.flush().unwrap();
    });
    canary("an empty create", |fs| {
        drop(fs.create(&dir().join("x")).unwrap());
    });
    canary("a new directory", |fs| {
        fs.create_dir_all(&dir().join("lost")).unwrap();
    });
    canary("a directory sync alone", |fs| {
        fs.sync_dir(dir()).unwrap();
    });
    canary("a rename", |fs| {
        fs.rename(&dir().join("CURRENT"), &dir().join("CURRENT.x"))
            .unwrap();
    });
    canary("a remove", |fs| {
        let name = fs.list(&dir().join("wal")).unwrap().pop().unwrap();
        fs.remove(&dir().join("wal").join(name)).unwrap();
    });
    canary("a read-write open", |fs| {
        drop(open(fs, opts(0)).unwrap());
    });
    // And reads alone pass.
    let (fs, m) = store(&opts(0));
    let r = without_mutation(&fs, |fs| {
        let _ = fs.read_all(&dir().join("CURRENT"));
        let _ = fs.list(dir());
        m.len()
    });
    assert!(r.is_ok(), "reads alone flagged: {:?}", r.err().map(|e| e.1));
}

/// Canary for test 3's file-list check: a planted file is seen.
#[test]
fn canary_file_list_check_sees_a_new_file() {
    let (fs, _) = store(&opts(0));
    let before = paths(&fs, Path::new("/"));
    drop(fs.create(&dir().join("seal.tmp")).unwrap());
    assert_ne!(paths(&fs, Path::new("/")), before);
}
