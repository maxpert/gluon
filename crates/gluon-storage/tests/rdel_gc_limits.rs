//! Slice 049e §5.6 (`the design notes`; rulings
//! 1, 3, 4 and 5): 049d's known limits (b).
//!
//! - **Limit 2, a held resident never demoted** (moot under option A, a
//!   guard): `refusal_ends_when_held_resident_released_{manual,threads}`.
//!   049d's latch case (`rdel_e2e_review3::m1_case`): 3,000,000 keys in
//!   L1, every L1 table loaded, promoted and held by a positioned reader;
//!   then up to 60,000 disjoint range deletes with a flush every 3,000.
//!   Under option A no refusal arises: every delete and flush returns
//!   `Ok`, `carry_refusals` stays 0, and after the readers drop a write
//!   succeeds within the watchdog with no `compact()` call (`Manual`: the
//!   worker's step, `run_background_once`).
//! - **L-C, kept as low** (ruling 5, a guard): `large_carry_metadata_
//!   overrun_bounded`: a snapshot below 110,000 disjoint deletes in L0
//!   tables of 3,000, then `compact()`, sampled at every table create,
//!   append and sync. At every sample the metadata share holds at most its
//!   limit plus one piece's borrow, taken as the largest output section's
//!   list (`FragList::memory_bytes()` of its fragments, built by the test
//!   with exact totals); the total stays within the budget; `over` is clear
//!   after the job.
//! - **Limit 4, the section buffer** (ruling 4, option (b): the carry's
//!   admission covers the section's page buffer):
//!   `section_buffer_within_terms_at_min_compaction_term`: a small
//!   compaction term (64 KiB tables, L0's stop trigger 4),
//!   `table_range_del_bytes` at its largest allowed value (16 MiB), and a
//!   snapshot below 15,000 disjoint deletes with 100-byte bounds, flushed
//!   every 1,000 (each flush's triggered L0 pick carries every fragment so
//!   far), then `compact()`: no carry is refused, every fragment is
//!   carried, and the sections pass 2.5 MB in all (049d's threshold; how
//!   they are cut into outputs is the implementation's). Sampled at every table create, append and sync (the
//!   section's pages included), the background share stays within its
//!   limit. (A section at the 16 MiB cap itself needs a carry larger than
//!   any room at this term: see the report.)
//!
//! Every body runs under a watchdog (a channel wait, no sleeps).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_gc_limits`.

mod rdel_e2e_util;
mod rdel_gc_util;
mod rdel_util;

use std::sync::Arc;
use std::sync::mpsc::channel;
use std::time::Duration;

use gluon_storage::budget::reserve_terms;
use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::range_del::FragListBuilder;
use gluon_storage::{Db, IterOptions, Options, WriteBatch};

use rdel_e2e_util::{disk, open_ok};
use rdel_gc_util::{self as gc, dkey, open_probed, shuffled, watch};

const MIB: u64 = 1 << 20;

fn ddel(db: &Db, i: u64) -> gluon_storage::Result<u64> {
    db.delete_range(&dkey(i, b'a'), Some(&dkey(i, b'b')))
}

// ---------------------------------------------------------------------------
// Limit 2: a held resident never demoted

/// 049d's M1 options: 8 MiB memtables, 256 KiB tables, L0's trigger and
/// stop at 8, everything below in L1, a 10 MiB metadata share.
fn m1_opts(mode: Background) -> Options {
    let mut o = Options::default();
    o.background = mode;
    o.memtable_bytes = 8 << 20;
    o.max_imms = 4;
    o.table_bytes = 256 << 10;
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 8;
    o.level_base_bytes = 1 << 40;
    o.memtable_range_del_bytes = 256 << 10;
    o.table_range_del_bytes = 16 << 10;
    o.metadata_limit = Some(10 * MIB);
    o.reserve_bytes = Some(0);
    o
}

const M1_L1: u64 = 3_000_000;

fn bkey(i: u64) -> Vec<u8> {
    format!("b{i:010}").into_bytes()
}

fn held_resident_case(mode: Background) {
    let name = format!("limit 2: a held resident, never demoted ({mode:?})");
    let ctx_name = name.clone();
    watch(&name, Duration::from_secs(90), move |step| {
        let ctx = ctx_name.as_str();
        let o = m1_opts(mode);
        let fs = SimFs::new();
        let db = Arc::new(open_ok(&fs, &o, ctx));
        step.at("L1 of 3,000,000 keys");
        for c in 0..M1_L1 / 1_000 {
            let mut b = WriteBatch::new();
            for i in c * 1_000..(c + 1) * 1_000 {
                b.put(&bkey(i), b"v");
            }
            db.write(&b, false)
                .unwrap_or_else(|e| panic!("{ctx}: write {c}: {e}"));
            if c % 50 == 49 {
                db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
            }
            if c % 1_000 == 999 {
                db.compact_all()
                    .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
            }
        }
        db.compact_all()
            .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        step.at("gets that load and promote the L1 tables");
        for _ in 0..2 {
            for i in (0..M1_L1).step_by(53) {
                db.get(&bkey(i))
                    .unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
            }
        }
        let shape = db.shape().tables;
        assert!(
            shape.first().copied().unwrap_or(0) == 0 && shape.get(1).copied().unwrap_or(0) > 0,
            "{ctx}: fixture: L1 only, {shape:?}"
        );
        step.at("readers positioned in every L1 table");
        let mut its = Vec::new();
        for i in (0..M1_L1).step_by(2_000) {
            let mut it = db
                .iter(IterOptions::default())
                .unwrap_or_else(|e| panic!("{ctx}: iter: {e}"));
            it.seek(&bkey(i))
                .unwrap_or_else(|e| panic!("{ctx}: seek: {e}"));
            its.push(it);
        }
        step.at("disjoint range deletes with the residents held");
        for j in 0..60_000u64 {
            let i = if j % 2 == 0 { j / 2 } else { 1_000_000 - j / 2 };
            ddel(&db, i).unwrap_or_else(|e| {
                panic!(
                    "{ctx}: delete {j} refused while the readers are held (option A: no \
                     refusal arises): {e}; {:?}; {:?}",
                    db.memory_usage(),
                    db.shape().tables
                )
            });
            if j % 3_000 == 2_999 {
                db.flush().unwrap_or_else(|e| {
                    panic!(
                        "{ctx}: flush after delete {j} refused while the readers are held: {e}; \
                         {:?}",
                        db.memory_usage()
                    )
                });
                let u = db.memory_usage();
                assert_eq!(
                    u.carry_refusals,
                    0,
                    "{ctx}: after delete {j}: a carry was refused while the readers are held \
                     (option A); {u:?}; {:?}",
                    db.shape().tables
                );
            }
        }
        step.at("the readers drop");
        drop(its);
        step.at("a write after the readers left, with no compact() call");
        let w = match mode {
            Background::Manual => {
                let (tx, rx) = channel();
                let d = Arc::clone(&db);
                let writer = std::thread::spawn(move || {
                    let _ = tx.send(d.put(b"after", b"v"));
                });
                for _ in 0..64 {
                    match db.run_background_once() {
                        Ok(true) => {}
                        Ok(false) => break,
                        Err(e) => panic!("{ctx}: run_background_once: {e}"),
                    }
                }
                step.at("the write after the background steps");
                let w = rx
                    .recv_timeout(Duration::from_secs(30))
                    .unwrap_or_else(|e| panic!("{ctx}: the write is still waiting ({e:?})"));
                writer.join().unwrap();
                w
            }
            _ => db.put(b"after", b"v"),
        };
        w.unwrap_or_else(|e| panic!("{ctx}: the write after the readers left: {e}"));
        let u = db.memory_usage();
        assert_eq!(
            u.carry_refusals, 0,
            "{ctx}: carry refusals at the end; {u:?}"
        );
        assert_eq!(
            db.get(b"after").unwrap().as_deref(),
            Some(&b"v"[..]),
            "{ctx}: the write after the readers"
        );
        for i in (0..M1_L1).step_by(99_991) {
            assert_eq!(
                db.get(&bkey(i)).unwrap().as_deref(),
                Some(&b"v"[..]),
                "{ctx}: b{i:010}"
            );
        }
        for j in (0..60_000u64).step_by(997) {
            let i = if j % 2 == 0 { j / 2 } else { 1_000_000 - j / 2 };
            assert_eq!(db.get(&dkey(i, b'a')).unwrap(), None, "{ctx}: d{i:08}a");
        }
    });
}

#[test]
fn refusal_ends_when_held_resident_released_manual() {
    held_resident_case(Background::Manual);
}

#[test]
fn refusal_ends_when_held_resident_released_threads() {
    held_resident_case(Background::Threads);
}

// ---------------------------------------------------------------------------
// L-C: the metadata share's overrun during a large carry

/// The in-memory list of `frags` (disjoint, as read from a section), its
/// builder sized by the exact totals: what one piece takes.
fn list_bytes(frags: &[disk::Frag]) -> u64 {
    let n = frags.len();
    let q: usize = frags.iter().map(|f| f.seqs.len()).sum();
    let k: usize = frags
        .iter()
        .map(|f| f.start.len() + f.end.as_ref().map_or(0, Vec::len))
        .sum();
    let mut b = FragListBuilder::with_capacity(n, q, k);
    for f in frags {
        b.push(&f.start, f.end.as_deref(), &f.seqs)
            .unwrap_or_else(|e| panic!("list_bytes: push: {e:?}"));
    }
    b.finish().memory_bytes()
}

#[test]
fn large_carry_metadata_overrun_bounded() {
    let name = "L-C: a snapshot below 110,000 disjoint deletes, compact()";
    watch(name, Duration::from_secs(60), move |step| {
        let ctx = name;
        const N: u64 = 110_000;
        const SEED: u64 = 49_044;
        let mut o = Options::default();
        o.background = Background::Manual;
        o.l0_compaction_trigger = 64;
        o.l0_stop_trigger = 64;
        let fs = SimFs::new();
        let (db, probe) = open_probed(&fs, &o, ctx);
        let snap = db.snapshot();
        step.at("L0 tables of deletes");
        for i in (0..N).step_by(100) {
            db.put(&dkey(i, b'a'), b"dead").unwrap();
            db.put(&dkey(i, b'c'), b"live").unwrap();
        }
        for (j, &i) in shuffled(N, SEED).iter().enumerate() {
            ddel(&db, i).unwrap_or_else(|e| panic!("{ctx} (seed {SEED}): delete {j}: {e}"));
            if j % 3_000 == 2_999 {
                db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
            }
        }
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        let before: Vec<u64> = disk::tables(&fs).iter().map(|(_, t)| t.number).collect();
        step.at("compact(), sampled");
        probe.arm();
        db.compact()
            .unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
        let peaks = probe.disarm();
        let after = db.memory_usage();
        step.at("the outputs' pieces");
        let piece = disk::tables(&fs)
            .iter()
            .filter(|(_, t)| !before.contains(&t.number))
            .map(|(_, t)| list_bytes(&disk::table_frags(&fs, t)))
            .max()
            .unwrap_or(0);
        let limit = after.metadata.limit;
        eprintln!(
            "{ctx}: {} samples; metadata peak {} B (at {}) of {limit} B, one piece {piece} B; \
             total peak {} B (at {}); after {after:?}",
            peaks.samples, peaks.meta, peaks.meta_at, peaks.total, peaks.total_at
        );
        assert!(peaks.samples > 0, "{ctx}: fixture: no sample");
        assert!(
            piece > 0,
            "{ctx}: fixture: the outputs carry the fragments (a snapshot is held)"
        );
        assert!(
            peaks.meta <= limit + piece,
            "{ctx}: L-C: the metadata share held {} B (at {}), past its {limit} B limit plus \
             one piece's borrow ({piece} B)",
            peaks.meta,
            peaks.meta_at
        );
        assert!(
            peaks.total <= after.budget,
            "{ctx}: {} B live (at {}), over the {} B budget",
            peaks.total,
            peaks.total_at,
            after.budget
        );
        assert!(!after.over, "{ctx}: `over` is set after the job: {after:?}");
        drop(snap);
    });
}

// ---------------------------------------------------------------------------
// Limit 4: the section buffer at a minimum compaction term

#[test]
fn section_buffer_within_terms_at_min_compaction_term() {
    let name = "limit 4: a multi-MB section at a small compaction term";
    watch(name, Duration::from_secs(60), move |step| {
        let ctx = name;
        const N: u64 = 15_000;
        const EVERY: u64 = 1_000;
        const BOUND: usize = 100;
        const SEED: u64 = 49_047;
        let bounds = |i: u64| {
            let mut s = format!("k{i:05}").into_bytes();
            s.resize(BOUND, b'a');
            let mut e = s.clone();
            e[BOUND - 1] = b'b';
            (s, e)
        };
        let mut o = Options::default();
        o.background = Background::Manual;
        o.memtable_bytes = 8 << 20;
        o.max_imms = 4;
        o.table_bytes = 64 << 10;
        o.l0_compaction_trigger = 2;
        o.l0_stop_trigger = 4;
        o.level_base_bytes = 1 << 40;
        o.memtable_range_del_bytes = 256 << 10;
        o.table_range_del_bytes = 16 << 20;
        o.reserve_bytes = Some(0);
        let (_, comp_term) = reserve_terms(&o);
        let fs = SimFs::new();
        let (db, probe) = open_probed(&fs, &o, ctx);
        let snap = db.snapshot();
        step.at("deletes, a flush (and its triggered L0 pick) every 1,000");
        probe.arm();
        for (j, &i) in shuffled(N, SEED).iter().enumerate() {
            let (s, e) = bounds(i);
            db.delete_range(&s, Some(&e))
                .unwrap_or_else(|err| panic!("{ctx} (seed {SEED}): delete {j}: {err}"));
            if j as u64 % EVERY == EVERY - 1 {
                db.flush()
                    .unwrap_or_else(|e| panic!("{ctx}: flush after delete {j}: {e}"));
            }
        }
        step.at("compact()");
        db.compact()
            .unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
        let peaks = probe.disarm();
        let u = db.memory_usage();
        let stats = db.range_del_stats();
        let biggest = stats
            .tables
            .iter()
            .map(|t| t.section_bytes)
            .max()
            .unwrap_or(0);
        let total: u64 = stats.tables.iter().map(|t| t.section_bytes).sum();
        let carried: u64 = stats.tables.iter().map(|t| u64::from(t.rd_fragments)).sum();
        eprintln!(
            "{ctx}: compaction term {comp_term} B; background peak {} B (at {}) of {} B; \
             sections {total} B in {} tables, the largest {biggest} B; {} samples; {u:?}",
            peaks.bg,
            peaks.bg_at,
            u.background.limit,
            stats.tables.len(),
            peaks.samples
        );
        assert_eq!(
            u.carry_refusals, 0,
            "{ctx}: no carry refused (option A); {u:?}"
        );
        assert_eq!(
            carried, N,
            "{ctx}: fixture: every fragment carried (a snapshot holds them all)"
        );
        assert!(
            total >= 5 * MIB / 2,
            "{ctx}: fixture: the sections hold more than 2.5 MB (049d's limit 4): {total} B"
        );
        assert!(
            peaks.bg <= u.background.limit,
            "{ctx}: limit 4: the background share held {} B (at {}), over its {} B limit (the \
             section's page buffer outside the carry's admission)",
            peaks.bg,
            peaks.bg_at,
            u.background.limit
        );
        gc::within_budget(&u, ctx);
        drop(snap);
    });
}
