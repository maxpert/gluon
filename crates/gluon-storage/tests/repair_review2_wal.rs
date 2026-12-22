//! Repair moves the WAL segments that open would refuse out of the way before
//! it commits, so that a crash or a failed move after the commit leaves a
//! store that opens.
//!
//! Every store here is `repair_review2_util::wal_store`: the fixture plus
//! 2,000 synced puts of `zz` keys over WAL segments of 64 KiB.
//!
//! - **A crash after the commit** ([`h2_crash_after_the_commit_opens`]): the
//!   newest segment's header damaged, so the chain marks it damaged. A crash
//!   (power loss and process crash) at the first event after the commit's
//!   directory sync: `Db::open` with `paranoid_checks` succeeds and reads the
//!   model, the `zz` puts that survive are a prefix, and the damaged segment
//!   is in `lost/` byte for byte, moved there before the commit.
//! - **A failed removal** ([`h2_failed_wal_moves_after_the_commit_open`]):
//!   the same store, no crash, but every rename or removal of a file in
//!   `wal/` after the commit fails. `Db::open` succeeds and the damaged
//!   segment is in `lost/`.
//! - **No chain reads** ([`no_chain_crash_after_the_commit_opens`]):
//!   the manifest's floor segment's header damaged, so no chain reads from
//!   the floor (`repair.rs`, `read_wal`'s "no chain reads" path). The same
//!   crash after the commit: `Db::open` succeeds, and every segment at or
//!   above the floor, all of which lost bytes, is in `lost/` byte for byte.
//! - **A crash before the commit**
//!   ([`h2_crash_before_the_commit_keeps_the_old_store`]): the first store
//!   again, a crash at the creation of `CURRENT.tmp` and after each rename
//!   into `lost/` and each sync of `lost/` issued before the switch onto
//!   `CURRENT`. The old store opens (without `paranoid_checks`, as before the
//!   repair it opens only without it) and reads exactly what it read before
//!   the repair; the damaged segment is in `wal/` or `lost/`, never gone.
//! - **The manifest lost** ([`manifest_lost_damaged_lowest_segment_is_lost`]):
//!   `CURRENT` damaged (manifest lost) and the lowest segment's header
//!   damaged, the segment holding records, so the chain is found from a later
//!   floor. `wal.bytes_lost` counts the damaged segment's bytes past its
//!   header, `lost()` is true, and after a crash after the commit the segment
//!   is in `lost/` byte for byte and the store opens.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 4; 2 for the cuts before the
//! commit), `GLUON_CRASH_SEED=n` replays one. Every failure names its seed.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::collections::BTreeSet;

use gluon_storage::Db;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::repair::RepairReport;

use repair_review1_util::{Phase, lost_holding};
use repair_review2_util::{
    PUTS, Rec, crash_after_commit, crash_at, lenient, per_seed, reads, record_events, wal_dir,
    wal_segments, wal_store, zz_present,
};
use repair_util::{arc, check_reads, dir, flip, model, opts, ropts, run_repair, seeds, state};
use verify_util::wal_records;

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

/// What `lost/` holds besides tables, for messages.
fn lost_non_tables(fs: &dyn Fs) -> Vec<String> {
    repair_util::lost_files(fs)
        .into_keys()
        .filter(|n| !n.ends_with(".gtb"))
        .collect()
}

/// A damaged WAL segment: its name, its bytes after the damage, and the
/// number of records it held before.
struct Damaged {
    name: String,
    bytes: Vec<u8>,
    records: usize,
}

/// Flips bit 4 of header byte 0x10 of segment `seg` (a closed store): the
/// header no longer verifies.
fn damage_header(fs: &SimFs, seg: &(u64, String, Vec<u8>)) -> Damaged {
    let (_, name, clean) = seg;
    let records = wal_records(clean).len();
    assert!(
        records >= 1,
        "test bug: segment {name} ({} B) holds no record",
        clean.len()
    );
    let bytes = flip(&*arc(fs), &wal_dir().join(name), 0x10);
    Damaged {
        name: name.clone(),
        bytes,
        records,
    }
}

/// The fixture with the newest segment's header damaged. Returns the store,
/// the damaged segment, and the WAL's bytes.
fn h2_store() -> (SimFs, Damaged, u64) {
    let fs = wal_store();
    let segs = wal_segments(&fs);
    let total: u64 = segs.iter().map(|s| s.2.len() as u64).sum();
    let newest = segs.last().expect("test bug: no segment");
    assert!(
        wal_records(&newest.2).len() >= 2,
        "test bug: the newest segment {} holds {} records",
        newest.1,
        wal_records(&newest.2).len()
    );
    let d = damage_header(&fs, newest);
    (fs, d, total)
}

/// The report's WAL loss covers the damaged segment past its header, and
/// `lost()` is true.
fn assert_counts(r: &RepairReport, d: &Damaged, total: u64, ctx: &str) {
    let floor = d.bytes.len() as u64 - 64;
    assert!(
        r.wal.bytes_lost >= floor && r.wal.bytes_lost <= total,
        "{ctx}: wal.bytes_lost {} outside [{floor}, {total}] (the damaged segment {}'s bytes \
         past its header, the WAL's bytes); report {r:?}",
        r.wal.bytes_lost,
        d.name
    );
    assert!(r.lost(), "{ctx}: lost() is false; report {r:?}");
}

/// The `zz` puts that read are a prefix, missing at most `records` puts.
fn assert_zz_prefix(db: &Db, records: usize, ctx: &str) {
    let present = zz_present(db, ctx);
    let kept = present.iter().take_while(|p| **p).count();
    assert!(
        present[kept..].iter().all(|p| !p),
        "{ctx}: the zz puts that survive are not a prefix"
    );
    let missing = PUTS as usize - kept;
    assert!(
        missing <= records,
        "{ctx}: {missing} zz puts missing, more than the damaged segment's {records} records"
    );
}

/// After a crash past the commit: the damaged segments are in `lost/` byte
/// for byte (checked before open, which might move them itself), then
/// `Db::open` with `paranoid_checks` succeeds.
fn open_after_commit(img: &SimFs, segs: &[&Damaged], ctx: &str) -> Db {
    let a = arc(img);
    for d in segs {
        assert!(
            lost_holding(&*a, &d.bytes).is_some(),
            "{ctx}: the damaged WAL segment {} is not in lost/ byte for byte (it is moved \
             there before the commit); lost/ holds, besides tables, {:?}; wal/ holds {:?}",
            d.name,
            lost_non_tables(&*a),
            a.list(&wal_dir()).unwrap_or_default()
        );
    }
    let o = opts();
    assert!(
        o.paranoid_checks,
        "test bug: opts() without paranoid_checks"
    );
    Db::open(arc(img), dir(), o).unwrap_or_else(|e| {
        panic!(
            "{ctx}: Db::open (paranoid_checks) after the crash: {e}; wal/ holds {:?}",
            a.list(&wal_dir()).unwrap_or_default()
        )
    })
}

// ───────────────────────────── segments set aside before the commit ─────────────────────────────

#[test]
fn h2_crash_after_the_commit_opens() {
    let (base, d, total) = h2_store();
    let old_log = state(&arc(&base), dir()).log_number;
    // The report, from a run without a crash.
    let r = run_repair(&base.fork(), &ropts(), "newest segment damaged, no crash");
    assert_counts(&r, &d, total, "newest segment damaged, no crash");

    per_seed(
        &seeds(4),
        "the newest segment's header damaged, a crash right after the commit",
        &|seed, kind, ctx| {
            let img = crash_after_commit(&base, &ropts(), kind, seed, ctx);
            assert_ne!(
                state(&arc(&img), dir()).log_number,
                old_log,
                "test bug: {ctx}: the store after the crash is the old one"
            );
            let db = open_after_commit(&img, &[&d], ctx);
            reads_model(&db, ctx);
            assert_zz_prefix(&db, d.records, ctx);
            db.close()
                .unwrap_or_else(|e| panic!("{ctx}: close after the crash: {e}"));
        },
    );
}

#[test]
fn h2_failed_wal_moves_after_the_commit_open() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};

    use bg_util::{Ev, HookFs};
    use gluon_storage::repair::repair;
    use repair_review1_util::{Commit, eio};

    let (fs, d, total) = h2_store();
    let ctx = "the newest segment's header damaged, every move or removal of a wal/ file \
               after the commit fails";
    let hook = HookFs::over(&fs);
    let commit = Commit::new();
    let failed = Arc::new(AtomicUsize::new(0));
    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    {
        let (c, failed, seen) = (commit.clone(), Arc::clone(&failed), Arc::clone(&seen));
        let wal = wal_dir();
        hook.set_hook(move |e| {
            let ph = c.see(e);
            let p = match *e {
                Ev::Rename(from, _) => Some(from),
                Ev::Remove(p) => Some(p),
                _ => None,
            };
            if ph == Phase::Committed
                && let Some(p) = p
                && p.parent() == Some(wal.as_path())
            {
                failed.fetch_add(1, Ordering::Relaxed);
                seen.lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(p.display().to_string());
                return Err(eio());
            }
            Ok(())
        });
    }
    let r = repair(hook.clone() as Arc<dyn Fs>, dir(), &ropts()).unwrap_or_else(|e| {
        panic!(
            "{ctx}: repair returned Err: {e:?} (phase {:?}; past the commit nothing may \
             fail)",
            commit.phase()
        )
    });
    hook.clear_hook();
    let show = format!(
        "{ctx} (failed after the commit: {:?}); report {r:?}",
        seen.lock().unwrap_or_else(|p| p.into_inner())
    );
    assert_counts(&r, &d, total, &show);
    let a = arc(&fs);
    assert!(
        lost_holding(&*a, &d.bytes).is_some(),
        "{show}: the damaged segment {} is not in lost/ byte for byte; lost/ holds, \
         besides tables, {:?}",
        d.name,
        lost_non_tables(&*a)
    );
    let db = Db::open(arc(&fs), dir(), opts()).unwrap_or_else(|e| {
        panic!(
            "{show}: Db::open (paranoid_checks) after the repair: {e} (the same \
             happens when the post-commit remove fails); wal/ holds {:?}",
            a.list(&wal_dir()).unwrap_or_default()
        )
    });
    reads_model(&db, ctx);
    assert_zz_prefix(&db, d.records, ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

#[test]
fn no_chain_crash_after_the_commit_opens() {
    let fs = wal_store();
    let floor = state(&arc(&fs), dir()).log_number;
    let segs = wal_segments(&fs);
    let total: u64 = segs.iter().map(|s| s.2.len() as u64).sum();
    let fseg = segs
        .iter()
        .find(|s| s.0 == floor)
        .unwrap_or_else(|| panic!("test bug: no floor segment {floor} in {segs:?}"));
    let d = damage_header(&fs, fseg);
    // Every segment at or above the floor lost every byte: each must be in
    // lost/ byte for byte (the damaged one moved there, the others copied).
    let rest: Vec<Damaged> = wal_segments(&fs)
        .into_iter()
        .filter(|s| s.0 > floor)
        .map(|(_, name, bytes)| Damaged {
            name,
            records: wal_records(&bytes).len(),
            bytes,
        })
        .collect();
    assert!(!rest.is_empty(), "test bug: only the floor segment");
    let r = run_repair(&fs.fork(), &ropts(), "no chain reads, no crash");
    assert_counts(&r, &d, total, "no chain reads, no crash");

    per_seed(
        &seeds(4),
        "the floor segment's header damaged (no chain reads), a crash right after the commit",
        &|seed, kind, ctx| {
            let img = crash_after_commit(&fs, &ropts(), kind, seed, ctx);
            let mut all: Vec<&Damaged> = vec![&d];
            all.extend(rest.iter());
            let db = open_after_commit(&img, &all, ctx);
            // Every key reads without error (the WAL's writes are lost).
            let _ = reads(&db, ctx);
            db.close()
                .unwrap_or_else(|e| panic!("{ctx}: close after the crash: {e}"));
        },
    );
}

#[test]
fn h2_crash_before_the_commit_keeps_the_old_store() {
    let (base, d, _) = h2_store();
    // What the damaged store reads before any repair (it opens only without
    // paranoid_checks: the chain marks its newest segment damaged).
    let before = {
        let f = base.fork();
        let db = Db::open(arc(&f), dir(), lenient())
            .unwrap_or_else(|e| panic!("test bug: the damaged store does not open lenient: {e}"));
        let v = reads(&db, "the damaged store before the repair");
        db.close().expect("test: close");
        v
    };
    // The cut points, from a reference run: the creation of CURRENT.tmp,
    // and the event after each rename into lost/ and after each sync of
    // lost/ before the switch.
    let (res, log, _) = record_events(&base, &ropts());
    res.unwrap_or_else(|e| panic!("reference repair of the damaged store returned Err: {e:?}"));
    let mut cuts: Vec<usize> = Vec::new();
    for (i, (ph, rec)) in log.iter().enumerate() {
        if *ph != Phase::Before {
            break;
        }
        match rec {
            Rec::Create(p) if p == "CURRENT.tmp" => cuts.push(i),
            Rec::Rename(_, to) if to.starts_with("lost/") => cuts.push(i + 1),
            Rec::SyncDir(p) if p == "lost" => cuts.push(i + 1),
            _ => {}
        }
    }
    cuts.sort_unstable();
    cuts.dedup();
    assert!(
        log.iter()
            .any(|(_, r)| matches!(r, Rec::Create(p) if p == "CURRENT.tmp")),
        "test bug: the reference repair never created CURRENT.tmp"
    );

    for at in cuts {
        let what =
            format!("a crash at event {at} (before the commit) of the damaged store's repair");
        per_seed(&seeds(2), &what, &|seed, kind, ctx| {
            let (img, hit) = crash_at(&base, &ropts(), at, kind, seed);
            let ctx = format!("{ctx} (cut at {hit:?})");
            let a = arc(&img);
            let in_wal = a.read_all(&wal_dir().join(&d.name)).ok();
            assert!(
                in_wal.as_deref() == Some(&d.bytes[..]) || lost_holding(&*a, &d.bytes).is_some(),
                "{ctx}: the damaged segment {} is in neither wal/ nor lost/ byte for byte",
                d.name
            );
            let db = Db::open(arc(&img), dir(), lenient()).unwrap_or_else(|e| {
                panic!(
                    "{ctx}: the old store does not open: {e} (a crash before the \
                     commit leaves the old store); wal/ holds {:?}",
                    a.list(&wal_dir()).unwrap_or_default()
                )
            });
            let got = reads(&db, &ctx);
            let wrong: Vec<usize> = (0..got.len()).filter(|&i| got[i] != before[i]).collect();
            assert!(
                wrong.is_empty(),
                "{ctx}: {} keys read differently from the store before the repair (indices \
                 into model keys then zz keys, first {:?})",
                wrong.len(),
                &wrong[..wrong.len().min(10)]
            );
            db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
        });
    }
}

// ───────────────────────────── the manifest lost ─────────────────────────────

#[test]
fn manifest_lost_damaged_lowest_segment_is_lost() {
    let fs = wal_store();
    let segs = wal_segments(&fs);
    let total: u64 = segs.iter().map(|s| s.2.len() as u64).sum();
    // Bit 4 of the manifest name's first hex digit: the manifest is lost.
    flip(&*arc(&fs), &dir().join("CURRENT"), 9);
    let d = damage_header(&fs, &segs[0]);
    let ctx0 = format!(
        "CURRENT damaged, the lowest segment {}'s header damaged ({} records, {} B), {} \
         segments",
        d.name,
        d.records,
        d.bytes.len(),
        segs.len()
    );
    let r = run_repair(&fs.fork(), &ropts(), &ctx0);
    assert!(
        r.manifest_rebuilt,
        "test bug: {ctx0}: the manifest was not rebuilt"
    );
    assert!(
        r.wal.records_merged > 0,
        "test bug: {ctx0}: no chain was found from a later floor (records merged 0); report \
         {r:?}"
    );
    assert_counts(&r, &d, total, &format!("{ctx0}"));

    per_seed(
        &seeds(4),
        &format!("{ctx0}, a crash right after the commit"),
        &|seed, kind, ctx| {
            let img = crash_after_commit(&fs, &ropts(), kind, seed, ctx);
            let db = open_after_commit(&img, &[&d], ctx);
            // The zz puts that read: a suffix, missing at most the damaged
            // segment's records.
            let present = zz_present(&db, ctx);
            let gone = present.iter().take_while(|p| !**p).count();
            assert!(
                present[gone..].iter().all(|p| *p),
                "{ctx}: the zz puts that survive are not a suffix"
            );
            assert!(
                gone <= d.records,
                "{ctx}: {gone} zz puts missing, more than the damaged segment's {} records",
                d.records
            );
            db.close()
                .unwrap_or_else(|e| panic!("{ctx}: close after the crash: {e}"));
        },
    );
}
