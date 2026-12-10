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
    assert!(!fs.exists(Path::new(DIR)), "a rejected open created the store");
}
