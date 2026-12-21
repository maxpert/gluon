//! Slice 059 review 1, L1 (`the design notes` §8):
//! `gluon-fsck --memory-budget <bytes>`.
//!
//! A store whose WAL tail holds 288 MiB of records (unsynced writes of
//! 1 MiB values, then one `sync_wal`; no flush, no table) is over the
//! room a read-only open at the default options may replay (the memtables
//! share, 192 MiB, plus the metadata share's unused bytes, all within the
//! default 256 MiB budget). So:
//!
//! - `gluon-fsck <dir>` exits 2, and its error names `--memory-budget`;
//! - `gluon-fsck <dir> --memory-budget 2147483648` replays it (2 GiB: the
//!   metadata share's unused bytes give the room) and exits 0, clean.
//!
//! The store is a `StdFs` directory under `$TMPDIR` (the RAM disk).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::StdFs;
use gluon_storage::{Db, Options, WriteBatch};

const BIN: &str = env!("CARGO_BIN_EXE_gluon-fsck");
const MIB: usize = 1 << 20;
/// 1 MiB values in the WAL tail.
const VALUES: u64 = 288;

fn root() -> PathBuf {
    std::env::temp_dir().join(format!("gluon-verify-fsck-budget-{}", std::process::id()))
}

/// Removes the directory when dropped.
struct Store(PathBuf);

impl Drop for Store {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn value(i: u64) -> Vec<u8> {
    let mut v = Vec::with_capacity(MIB + 8);
    let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    while v.len() < MIB {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v.extend_from_slice(&x.to_le_bytes());
    }
    v.truncate(MIB);
    v
}

/// The store: [`VALUES`] values of 1 MiB in the WAL, synced, closed.
fn build(d: &Path) {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 512 << 20;
    o.max_imms = 1;
    o.memory_budget = 2 << 30;
    o.wal_segment_bytes = 64 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    let db = Db::open(Arc::new(StdFs), d, o).unwrap_or_else(|e| panic!("build: open: {e}"));
    for i in 0..VALUES {
        let mut b = WriteBatch::new();
        b.put(format!("k{i:06}").as_bytes(), &value(i));
        db.write(&b, false)
            .unwrap_or_else(|e| panic!("build: write {i}: {e}"));
    }
    db.sync_wal().expect("build: sync_wal");
    let shape = db.shape();
    assert_eq!(
        shape.tables.iter().sum::<usize>(),
        0,
        "test bug: the records stay in the WAL, no table: {shape:?}"
    );
    db.close().expect("build: close");
}

fn fsck(dir: &Path, extra: &[&str]) -> Output {
    Command::new(BIN)
        .arg(dir)
        .args(extra)
        .output()
        .expect("test: run gluon-fsck")
}

fn text(o: &Output) -> String {
    format!(
        "exit {:?}\n--- stdout\n{}\n--- stderr\n{}",
        o.status.code(),
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

#[test]
fn l1_memory_budget_flag_admits_a_large_wal_tail() {
    let d = root().join("store");
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).expect("test: create the store dir");
    let _guard = Store(root());
    build(&d);

    let without = fsck(&d, &[]);
    assert_eq!(
        without.status.code(),
        Some(2),
        "a WAL tail over the default replay room: the read-only open fails, exit 2\n{}",
        text(&without)
    );
    let err = String::from_utf8_lossy(&without.stderr);
    assert!(
        err.contains("--memory-budget"),
        "the over-budget replay error names the flag --memory-budget\n{}",
        text(&without)
    );

    let with = fsck(&d, &["--memory-budget", "2147483648"]);
    assert_eq!(
        with.status.code(),
        Some(0),
        "--memory-budget 2 GiB admits the replay; the store is clean, exit 0\n{}",
        text(&with)
    );
    let out = String::from_utf8_lossy(&with.stdout);
    assert!(
        out.contains(&format!("wal records {VALUES}")),
        "the report counts every record\n{}",
        text(&with)
    );
}
