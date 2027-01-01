//! What repair does with damaged, unsynced and large WALs.
//!
//! - **A damaged segment above the tail**
//!   ([`a_damaged_segment_newer_than_the_tail_is_lost`]): 2,000 synced,
//!   acknowledged puts over segments of 64 KiB, then the newest segment's
//!   header damaged, so recovery's tail is the segment before it and the chain
//!   marks it damaged. Repair reports its bytes as lost (`wal.bytes_lost` at
//!   least its bytes past the header), `lost()` is true, and the segment is in
//!   `lost/` byte for byte. Repair does not salvage its records: the puts that
//!   survive are a prefix.
//! - **An unsynced tail** ([`an_unsynced_tail_is_sealed_before_the_commit`]):
//!   acknowledged writes, then a write whose WAL sync fails (its bytes stay
//!   readable but no later sync persists them), then a process crash. Repair
//!   of that image reads the failed write's record as recovery does; a power
//!   cut just before `CURRENT.tmp` is created (before the commit, after the
//!   new WAL segment that continues the old tail), then a power loss. The old
//!   store must still open: repair must make the old tail durable the engine's
//!   way (`wal::seal_recovered`: rewrite it into a fresh file), not with a
//!   `sync_file` that a failed sync made a no-op for those bytes.
//! - **The WAL's range tombstones**
//!   ([`wal_range_tombstones_count_in_the_budget`]): a store whose live WAL
//!   holds 5,200 range tombstones with bounds of 1 KiB each (over 10 MB of
//!   bounds) and one small table. Repaired with options whose background share
//!   fits the cursors many times over but not the WAL's range tombstones,
//!   repair returns `OverBudget` and writes nothing; with a share well above
//!   both, it repairs.
//!
//! Seeds (the power-loss images): `GLUON_CRASH_SEEDS` (default 4),
//! `GLUON_CRASH_SEED=n` replays one. Every failure names its seed.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_util;
mod verify_util;

use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gluon_storage::budget::background_reserve;
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Db, Error, Options, WriteBatch};

use bg_util::{Ev, HookFs};
use repair_review1_util::{is_current_tmp, lost_holding};
use repair_util::{
    arc, check_reads, dir, fill, flip, key, live_wal, model, opts, reopen, ropts, run_repair,
    seeds, sim_tables,
};
use verify_util::{image, wal_records};

fn reads_model(db: &Db, ctx: &str) {
    let m = model();
    let none = BTreeSet::<u64>::new();
    check_reads(
        db,
        &|i| m.get(&i).cloned().flatten(),
        &|i| none.contains(&i),
        ctx,
    );
}

// ───────────────────────────── a damaged segment above the tail ─────────────────────────────

fn zz(i: u64) -> Vec<u8> {
    format!("zz{i:08}").into_bytes()
}

#[test]
fn a_damaged_segment_newer_than_the_tail_is_lost() {
    const PUTS: u64 = 2_000;
    let fs = repair_util::fresh();
    let a = arc(&fs);
    let mut o = opts();
    o.wal_segment_bytes = 64 << 10;
    let db = Db::open(Arc::clone(&a), dir(), o).expect("test: open");
    for i in 0..PUTS {
        db.put(&zz(i), &[9u8; 100]).expect("test: put");
    }
    db.sync_wal().expect("test: sync_wal");
    db.close().expect("test: close");

    let wal = dir().join("wal");
    let mut segs: Vec<String> = a
        .list(&wal)
        .expect("test: list wal/")
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    segs.sort();
    assert!(segs.len() >= 3, "test bug: segments {segs:?}");
    let name = segs.last().cloned().expect("test bug: no segment");
    let path = wal.join(&name);
    let clean = a.read_all(&path).expect("test: read the segment");
    let recs = wal_records(&clean);
    assert!(
        recs.len() >= 2,
        "test bug: the newest segment {name} holds {} records ({} B)",
        recs.len(),
        clean.len()
    );
    let total: u64 = segs
        .iter()
        .map(|n| a.read_all(&wal.join(n)).expect("test: read").len() as u64)
        .sum();
    // Bit 4 of a header byte: the header no longer verifies.
    let damaged = flip(&*a, &path, 0x10);
    let ctx = format!(
        "the header of the newest segment {name} ({} B, {} synced records) damaged",
        clean.len(),
        recs.len()
    );

    let r = run_repair(&fs, &ropts(), &ctx);
    let show = format!("{ctx}; report {r:?}");
    let floor = clean.len() as u64 - 64;
    assert!(
        r.wal.bytes_lost >= floor,
        "{show}: wal.bytes_lost {} below the damaged segment's {floor} B past its header (all \
         of them are lost)",
        r.wal.bytes_lost
    );
    assert!(
        r.wal.bytes_lost <= total,
        "{show}: wal.bytes_lost {} above the WAL's {total} B",
        r.wal.bytes_lost
    );
    assert!(r.lost(), "{show}: lost() with synced records lost");
    assert!(
        lost_holding(&*a, &damaged).is_some(),
        "{show}: the damaged segment {name} is not in lost/ byte for byte; lost/ holds {:?}",
        repair_util::lost_files(&*a).keys().collect::<Vec<_>>()
    );

    let db = reopen(&fs, &ctx);
    reads_model(&db, &ctx);
    // The puts that survive are a prefix, and at most the damaged
    // segment's records are missing.
    let present: Vec<bool> = (0..PUTS)
        .map(|i| {
            db.get(&zz(i))
                .unwrap_or_else(|e| panic!("{ctx}: get zz{i}: {e}"))
                .is_some()
        })
        .collect();
    let kept = present.iter().take_while(|p| **p).count();
    assert!(
        present[kept..].iter().all(|p| !p),
        "{show}: the puts that survive are not a prefix"
    );
    let missing = PUTS as usize - kept;
    assert!(
        missing <= recs.len(),
        "{show}: {missing} puts missing, more than the damaged segment's {} records",
        recs.len()
    );
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

// ───────────────────────────── the old tail made durable ─────────────────────────────

#[test]
fn an_unsynced_tail_is_sealed_before_the_commit() {
    let base = repair_util::fresh();
    let db = Db::open(arc(&base), dir(), opts()).expect("test: open");
    let acked: Vec<u64> = (9_000..9_020).collect();
    for c in acked.chunks(4) {
        let mut b = WriteBatch::new();
        for &i in c {
            b.put(&key(i), &fill(i ^ 0x059C_0202, 300));
        }
        db.write(&b, true).expect("test: an acknowledged write");
    }
    let (records, _) = live_wal(&base);
    base.set_fail_syncs(true);
    let mut b = WriteBatch::new();
    for i in 9_100..9_104u64 {
        b.put(&key(i), &fill(i, 300));
    }
    assert!(
        db.write(&b, true).is_err(),
        "test bug: the write whose WAL sync fails returned Ok"
    );
    let img = base.crash(CrashKind::Process, &mut SimRng::new(0x059C_0201));
    drop(db);
    // The scenario: the failed write's record reads after the process
    // crash, and is not durable.
    assert_eq!(
        live_wal(&img).0,
        records + 1,
        "test bug: the unsynced record does not read after the process crash"
    );
    assert_eq!(
        live_wal(&img.fork().crash(CrashKind::PowerLoss, &mut SimRng::new(1))).0,
        records,
        "test bug: the unsynced record survives a power loss"
    );

    let mut failed = Vec::new();
    for seed in seeds(4) {
        let ctx = format!(
            "seed {seed}: a failed WAL sync, a process crash, then a repair cut before \
             CURRENT.tmp and a power loss"
        );
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let fs = img.fork();
            let hook = HookFs::over(&fs);
            let cut = Arc::new(AtomicBool::new(false));
            {
                let (sim, cut) = (fs.clone(), Arc::clone(&cut));
                hook.set_hook(move |e| {
                    if let Ev::Create(p) = e
                        && is_current_tmp(p)
                    {
                        sim.cut_power();
                        cut.store(true, Ordering::Relaxed);
                        return Err(std::io::Error::other("power cut before the commit"));
                    }
                    Ok(())
                });
            }
            let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &ropts());
            assert!(
                cut.load(Ordering::Relaxed),
                "{ctx}: the repair never created CURRENT.tmp: {:?}",
                res.map(|r| r.lost())
            );
            let after = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed ^ 0x059C_0203));
            let db = Db::open(arc(&after), dir(), opts()).unwrap_or_else(|e| {
                panic!(
                    "{ctx}: the old store does not open: {e} (the old tail must be made \
                     durable with wal::seal_recovered before a segment builds on it)"
                )
            });
            reads_model(&db, &ctx);
            for &i in &acked {
                assert_eq!(
                    db.get(&key(i))
                        .unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}")),
                    Some(fill(i ^ 0x059C_0202, 300)),
                    "{ctx}: acknowledged key {i}"
                );
            }
            db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
        }));
        if let Err(p) = r {
            eprintln!("{ctx} FAILED: {}", repair_util::panic_text(p.as_ref()));
            failed.push(seed);
        }
    }
    assert!(
        failed.is_empty(),
        "failing seeds {failed:?} (replay one with GLUON_CRASH_SEED=n)"
    );
}

// ───────────────────────────── the WAL's range tombstones ─────────────────────────────

/// Their bounds take 5,200 × 2 × 1,024 = 10,649,600 B: over one and a half times the
/// share of [`small_opts`] (7,030,368 B, with the builder of a table).
const RANGES: u64 = 5_200;
const BOUND: usize = 1_024;

/// Options whose background share is near its floor (about 6.7 MiB), as
/// `repair_refusals` uses.
fn small_opts() -> Options {
    let mut o = Options::plain();
    o.memtable_bytes = 8 << 20;
    o.max_imms = 1;
    o.l0_compaction_trigger = 1;
    o.l0_stop_trigger = 1;
    o.table_bytes = 64 << 10;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o
}

/// The bounds of range tombstone `i`: 1 KiB each, disjoint from every
/// other's.
fn bounds(i: u64) -> (Vec<u8>, Vec<u8>) {
    let mut s = format!("r{i:08}").into_bytes();
    let mut e = s.clone();
    s.resize(BOUND, b'a');
    e.resize(BOUND, b'b');
    (s, e)
}

/// One small table, then `RANGES` range tombstones left in the live WAL.
fn wal_ranges_store() -> SimFs {
    let fs = SimFs::new();
    let mut w = small_opts();
    w.memtable_bytes = 128 << 20;
    w.memtable_range_del_bytes = 16 << 20;
    w.memory_budget = 1 << 30;
    let db = Db::open(arc(&fs), dir(), w).expect("test: open");
    db.put(&key(1), &[1u8; 100]).expect("test: put");
    db.flush().expect("test: flush");
    let mut b = WriteBatch::new();
    for i in 0..RANGES {
        let (s, e) = bounds(i);
        b.delete_range(&s, Some(&e));
        if b.len() >= 50 {
            db.write(&b, true).expect("test: write");
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, true).expect("test: write");
    }
    db.close().expect("test: close");
    let ts = sim_tables(&fs);
    assert!(
        !ts.is_empty() && ts.iter().all(|t| t.footer.rd.is_none()),
        "test bug: the range tombstones reached a table"
    );
    let (records, _) = live_wal(&fs);
    assert!(
        records >= RANGES / 50,
        "test bug: the live WAL holds {records} records"
    );
    fs
}

#[test]
fn wal_range_tombstones_count_in_the_budget() {
    let fs = wal_ranges_store();
    let twin = fs.fork();
    let small = small_opts();
    let share = background_reserve(&small);
    // Each cursor holds one frame at most; the table's frame windows,
    // generously: 64 pages.
    let cursors = sim_tables(&fs).len() as u64 * 64 * 4096;
    let bound_bytes = RANGES * 2 * BOUND as u64;
    assert!(
        cursors * 4 < share && bound_bytes > share + share / 2,
        "test bug: cursors {cursors} B, WAL range tombstone bounds {bound_bytes} B, share \
         {share} B"
    );
    let ctx = format!(
        "the WAL's {RANGES} range tombstones ({bound_bytes} B of bounds) over a share of {share} \
         B that fits the cursors ({cursors} B at most)"
    );
    let before = image(&fs, dir());
    match repair(arc(&fs), dir(), &RepairOptions::new(small)) {
        Err(Error::OverBudget(_)) => {}
        other => panic!(
            "{ctx}: want OverBudget (the WAL's range tombstones count), got {:?}",
            other.map(|r| (r.wal, r.output_tables))
        ),
    }
    assert!(
        image(&fs, dir()) == before,
        "{ctx}: a repair refused OverBudget changed the store"
    );

    // The control: a share well above the need.
    let mut big = small_opts();
    big.table_bytes = 256 << 20;
    let share = background_reserve(&big);
    assert!(
        share >= 3 * (bound_bytes + cursors),
        "test bug: the control's share {share} B"
    );
    let r = repair(arc(&twin), dir(), &RepairOptions::new(big))
        .unwrap_or_else(|e| panic!("control (share {share} B): repair returned Err: {e:?}"));
    assert!(
        r.wal.records_merged >= RANGES / 50,
        "control: WAL records merged {}",
        r.wal.records_merged
    );
}
