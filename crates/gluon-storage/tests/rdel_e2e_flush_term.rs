//! Slice 049d, re-review ruling on the flush term (added by the
//! implementer): a flush's range tombstone work (`flush_range_dels`, the
//! flat copy of the memtable's list and the two lists derived from it) is
//! covered by the flush term at the configured list cap, up to its
//! maximum (16 MiB); the defaults' terms are unchanged.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_e2e_flush_term`.

mod rdel_e2e_util;

use gluon_storage::Options;
use gluon_storage::budget::{range_del_flush_bytes, reserve_terms};
use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;

use rdel_e2e_util::open_ok;

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;

/// The defaults' flush term is unchanged: its fixed part, its write
/// buffer and four blocks; the derived list caps (at most 256 KiB) add
/// nothing.
#[test]
fn default_flush_term_unchanged() {
    let o = Options::legacy_runs();
    assert_eq!(reserve_terms(&o).0, 1_589_248, "1.5 MiB + 4 × 4 KiB");
    for memtable_bytes in [4 * MIB, 16 * MIB, 64 * MIB, 256 * MIB] {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = memtable_bytes as usize;
        assert_eq!(
            reserve_terms(&o).0,
            1_589_248,
            "derived cap at {memtable_bytes} B"
        );
    }
}

/// The largest list cap (16 MiB, which needs 128 MiB memtables): the
/// flush term covers the flush's range tombstone work's bound at the cap,
/// and a flush of a list past the cap (the replay's, at the WAL's end)
/// charges the background share no more than the flush term.
#[test]
fn flush_term_covers_list_at_maximum_cap() {
    let ctx = "flush term at the 16 MiB list cap";
    let mut o = Options::legacy_runs();
    o.background = Background::Manual;
    o.memtable_bytes = 128 << 20;
    o.memtable_range_del_bytes = 16 * MIB;
    o.memory_budget = 1 << 30;
    o.reserve_bytes = Some(0);
    let (flush_term, _) = reserve_terms(&o);
    let cap = o.memtable_range_del_bytes;
    assert!(
        flush_term >= range_del_flush_bytes(cap),
        "{ctx}: the flush term {flush_term} B is below the list work's bound at the cap, {} B",
        range_del_flush_bytes(cap)
    );
    let fs = SimFs::new();
    let db = open_ok(&fs, &o, ctx);
    let limit = db.memory_usage().background.limit;
    // Keys under the deletes and beside them.
    for i in (0..100_000u64).step_by(997) {
        db.put(&bound(i, b'a'), b"dead").unwrap();
        db.put(&bound(i, b'c'), b"live").unwrap();
    }
    // Disjoint deletes with 1,000-byte bounds, 50 a batch, until the list
    // reaches its cap (the next write would seal it).
    let mut i = 0u64;
    loop {
        let mut b = gluon_storage::WriteBatch::new();
        for _ in 0..50 {
            b.delete_range(&bound(i, b'a'), Some(&bound(i, b'b')));
            i += 1;
        }
        db.write(&b, false)
            .unwrap_or_else(|e| panic!("{ctx}: delete {i}: {e}"));
        let list = db.range_del_stats().memtables[0];
        if list >= cap {
            break;
        }
        assert!(
            i < 100_000,
            "{ctx}: fixture: the list holds {list} B after {i} deletes"
        );
    }
    assert_eq!(db.shape().imms, 0, "{ctx}: fixture: nothing sealed");
    let list = db.range_del_stats().memtables[0];
    db.close().unwrap();
    // The replay flushes the list (past its cap) at the WAL's end.
    let db = open_ok(&fs, &o, ctx);
    let report = db.recovery_report();
    let stats = db.range_del_stats();
    eprintln!(
        "{ctx}: {i} deletes, list {list} B (cap {cap} B); flush term {flush_term} B, background \
         share {limit} B; the open's background peak {} B; {} tables with fragments",
        report.background_peak,
        stats.tables.len()
    );
    assert!(
        !stats.tables.is_empty() && stats.memtables.iter().all(|&b| b == 0),
        "{ctx}: the replay flushed the list: {stats:?}"
    );
    assert!(
        report.background_peak <= flush_term,
        "{ctx}: the replay's flush charged {} B of the background share, above the flush term \
         {flush_term} B",
        report.background_peak
    );
    assert!(report.background_peak <= limit, "{ctx}: over the share");
    for i in (0..i).step_by(997) {
        assert_eq!(db.get(&bound(i, b'a')).unwrap(), None, "{ctx}: {i} a");
        assert_eq!(
            db.get(&bound(i, b'c')).unwrap().as_deref(),
            Some(&b"live"[..]),
            "{ctx}: {i} c"
        );
    }
    // A 16 KiB more list cap than the defaults' largest adds its work.
    let mut d = Options::legacy_runs();
    d.memtable_range_del_bytes = 256 * KIB + 16 * KIB;
    assert!(reserve_terms(&d).0 > reserve_terms(&Options::legacy_runs()).0);
}

/// The 1,000-byte bound `{i:06}{c}` padded with `x`.
fn bound(i: u64, c: u8) -> Vec<u8> {
    let mut k = format!("{i:06}").into_bytes();
    k.push(c);
    k.resize(1000, b'x');
    k
}
