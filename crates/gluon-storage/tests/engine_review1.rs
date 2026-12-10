//! Slice 005, review round 1: regression tests.
//!
//! - M1: every option is checked against every downstream limit at open,
//!   so a bad option is `InvalidArgument` from `Db::open` and never a
//!   poisoned store at the first flush.

use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, Error, Options};

const DIR: &str = "/db";

fn small() -> Options {
    Options {
        memtable_bytes: 2048,
        wal_segment_bytes: 4096,
        block_bytes: 256,
        table_bytes: 2048,
        l0_compaction_trigger: 2,
        level_base_bytes: 8192,
        level_multiplier: 4,
        sync_writes: false,
    }
}

fn open_on(fs: Arc<dyn Fs>, opts: Options) -> Result<Db, Error> {
    Db::open(fs, Path::new(DIR), opts)
}

// ---------------------------------------------------------------------------
// M1

/// `block_bytes` above the table builder's limit (1 GiB) is rejected at
/// open, before anything is created. Before the fix, open succeeded and
/// the first flush failed inside `TableBuilder::new` and poisoned the store.
#[test]
fn m1_block_bytes_above_the_builder_limit_is_rejected_at_open() {
    let fs = SimFs::new();
    let opts = Options {
        block_bytes: 2 << 30,
        ..small()
    };
    let r = open_on(Arc::new(fs.clone()), opts);
    assert!(matches!(r, Err(Error::InvalidArgument(_))), "{:?}", r.err());
    assert!(
        !fs.exists(Path::new(DIR)),
        "a rejected open created the store"
    );
}

/// The other options with a downstream limit, each just past it, are
/// rejected at open too (see the round-1 report for each bound):
/// - `memtable_bytes` and `table_bytes` above 1 GiB: a table's index and
///   filter blocks are framed with `u32` lengths, so table targets stay far
///   below 4 GiB;
/// - `level_base_bytes = 0`, like `level_multiplier = 0`: every level's
///   target would be 0.
#[test]
fn m1_every_option_past_its_limit_is_rejected_at_open() {
    let cases = [
        (
            "block_bytes",
            Options {
                block_bytes: (1 << 30) + 1,
                ..small()
            },
        ),
        (
            "memtable_bytes",
            Options {
                memtable_bytes: (1 << 30) + 1,
                ..small()
            },
        ),
        (
            "table_bytes",
            Options {
                table_bytes: (1 << 30) + 1,
                ..small()
            },
        ),
        (
            "level_base_bytes",
            Options {
                level_base_bytes: 0,
                ..small()
            },
        ),
        (
            "l0_compaction_trigger",
            Options {
                l0_compaction_trigger: 0,
                ..small()
            },
        ),
        (
            "level_multiplier",
            Options {
                level_multiplier: 0,
                ..small()
            },
        ),
    ];
    for (what, opts) in cases {
        let fs = SimFs::new();
        let r = open_on(Arc::new(fs.clone()), opts);
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "{what}: {:?}",
            r.err()
        );
        assert!(!fs.exists(Path::new(DIR)), "{what}: open created the store");
    }
}

/// Every option exactly at its limit is accepted, and flush and compaction
/// then work: the open-time bounds agree with what the table builder, WAL
/// and compaction accept.
#[test]
fn m1_options_at_their_limits_flush_and_compact() {
    let opts = Options {
        memtable_bytes: 1 << 30,
        wal_segment_bytes: 0,
        block_bytes: 1 << 30,
        table_bytes: 1 << 30,
        l0_compaction_trigger: 1,
        level_base_bytes: 1,
        level_multiplier: 1,
        sync_writes: true,
    };
    let fs = SimFs::new();
    let db = open_on(Arc::new(fs.clone()), opts.clone()).unwrap();
    for i in 0..50u32 {
        db.put(format!("k{i:03}").as_bytes(), &i.to_le_bytes())
            .unwrap();
    }
    db.flush().unwrap();
    db.delete(b"k007").unwrap();
    db.flush().unwrap();
    db.compact().unwrap();
    db.put(b"k100", b"x").unwrap();
    let all = db.scan(b"", None, usize::MAX).unwrap();
    assert_eq!(all.len(), 50);
    assert_eq!(db.get(b"k007").unwrap(), None);
    drop(db);
    let db = open_on(Arc::new(fs), opts).unwrap();
    assert_eq!(db.get(b"k049").unwrap(), Some(49u32.to_le_bytes().to_vec()));
    assert_eq!(db.get(b"k100").unwrap(), Some(b"x".to_vec()));
    assert_eq!(db.scan(b"", None, usize::MAX).unwrap().len(), 50);
}
