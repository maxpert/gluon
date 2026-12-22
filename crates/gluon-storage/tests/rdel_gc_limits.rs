//! Slice 049e §5.6 (`the design notes`; §12
//! rulings 4 and 5 as amended by §13: option B keeps 049d's whole-list
//! carry and its D3 refusal): 049d's known limits (b).
//!
//! - **Limit 2, a held resident never demoted** (§13.3: the held-bytes
//!   counter, phase 4): `refusal_ends_when_held_resident_released_{manual,
//!   threads}`. 049d's latch case (`rdel_e2e_review3::m1_case`), sized so
//!   that no held resident is ever demoted: L1 holds 3,300,000 small keys
//!   in 8 MiB tables (written under a roomy metadata share, then reopened
//!   with a 12 MiB one), every L1 table loads Full and is held by one
//!   positioned reader, about half of them unpinned. Under a snapshot (so
//!   GC drops nothing), disjoint range deletes in L0 tables of 6,000 (a
//!   1 MiB list cap) until L0's pick at its stop trigger (8) is refused as
//!   a transient shortage: its carry needs more than the background share
//!   and the metadata share's unused bytes, but no more than the most a
//!   carry can have. Fixture checks: no table was demoted or evicted from
//!   the readers' positioning to the refusal, and the unpinned Full
//!   residents the readers held are more than the shortage. Then the
//!   readers drop: the residents are idle and the carry's borrow could
//!   evict them, but on `main` no counter tells them from held ones, so the
//!   refusal holds and the write returns `OverBudget`. Under 049e a write
//!   after the drop succeeds within the watchdog with no `compact()` call
//!   and no other release (`Manual`: the write on its own thread while the
//!   test runs `run_background_once`, the worker's step; `Threads`: the
//!   write alone), L0 drains and the retry is not refused again.
//! - **L-C, kept as low** (§13.5: a guard pinning today's bound under
//!   option B): `large_carry_metadata_overrun_bounded`: a snapshot below
//!   110,000 disjoint deletes in L0 tables of 3,000, then `compact()`,
//!   sampled at every table create, append and sync. At every sample the
//!   metadata share holds at most its limit plus the carry's borrow cap
//!   (one background share less the flush term's range tombstone part,
//!   049d's M-B ruling (d)); the total stays within the budget; `over` is
//!   clear after the job.
//! - **Limit 4, the section buffer** (ruling 4, option (b): the carry's
//!   admission covers the section's page buffer):
//!   `section_buffer_within_terms_at_min_compaction_term`: a small
//!   compaction term (64 KiB tables, L0's stop trigger 4: a 1.77 MB
//!   builder term), `table_range_del_bytes` at its largest allowed value
//!   (16 MiB), and a snapshot below 9,200 disjoint deletes with 100-byte
//!   bounds, flushed every 920 (each flush's triggered L0 pick carries
//!   every fragment so far into one L1 section), then `compact()`. Their
//!   list and output piece fit the carry's room, as 049d admits it, but
//!   the one section's pages (about 1.94 MB) pass the
//!   builder's term: on `main` the background share, sampled at every
//!   table create, append and sync, passes its limit while the section is
//!   written. Under 049e it stays within its limit: the job either fits
//!   with the page buffer admitted (every fragment carried) or is refused
//!   before any output (`OverBudget` from a write, a flush or
//!   `compact()`; counted; reads go on).
//!   `section_buffer_control_fits` is the control: 4,000 such deletes,
//!   which fit with their pages, must be carried with no refusal. (Under
//!   option B, 049d's whole-list carry, no section near 2.5 MB is
//!   admitted at this term: the list and its piece alone pass the room
//!   from about 9,360 fragments.)
//!
//! - **The D3 refusal stays** (§13.1, option B): `carry_refusal_text_
//!   does_not_name_049e`: decision 3's refusal store
//!   (`carry_cases::refusal_fixture`, a snapshot below every delete, so GC
//!   drops nothing): `compact()` is refused with `OverBudget`, counted, the
//!   store not poisoned, and the refusal's text no longer names 049e.
//!
//! Every body runs under a watchdog (a channel wait, no sleeps).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_gc_limits`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_e2e_util;
mod rdel_fmt_util;
mod rdel_gc_util;
mod rdel_util;

#[path = "rdel_e2e_util/built.rs"]
mod built;
#[path = "rdel_e2e_util/carry_cases.rs"]
mod carry_cases;

use std::sync::Arc;
use std::sync::mpsc::channel;
use std::time::Duration;

use gluon_storage::budget::{range_del_flush_bytes, reserve_terms};
use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::table_cache::{TableCharge, TableForm};
use gluon_storage::{Db, Error, IterOptions, Options, WriteBatch};

use rdel_e2e_util::{disk, open_ok};
use rdel_gc_util::{self as gc, dkey, open_probed, shuffled, watch};

const MIB: u64 = 1 << 20;

fn ddel(db: &Db, i: u64) -> gluon_storage::Result<u64> {
    db.delete_range(&dkey(i, b'a'), Some(&dkey(i, b'b')))
}

// ---------------------------------------------------------------------------
// Limit 2: a held resident never demoted

/// The latch case's options (049d's M1: 8 MiB memtables, 256 KiB tables,
/// L0's trigger and stop at 8, everything below in L1, no reserve file),
/// with a 1 MiB memtable list cap (so 8 L0 tables carry enough to pass
/// the room) and a 12 MiB metadata share.
fn held_opts(mode: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.background = mode;
    o.memtable_bytes = 8 << 20;
    o.max_imms = 4;
    o.table_bytes = 256 << 10;
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 8;
    o.level_base_bytes = 1 << 40;
    o.memtable_range_del_bytes = MIB;
    o.table_range_del_bytes = 16 << 10;
    o.metadata_limit = Some(12 * MIB);
    o.reserve_bytes = Some(0);
    o
}

/// Keys in L1, and the deletes in each L0 table (a list of about 450 KB,
/// below the 1 MiB cap).
const HELD_L1: u64 = 3_300_000;
const HELD_PER_L0: u64 = 6_000;

fn bkey(i: u64) -> Vec<u8> {
    format!("b{i:010}").into_bytes()
}

/// `(count, bytes)` of the loaded tables of the current version that
/// `keep` selects (`Db::table_charges`).
fn charges(db: &Db, keep: impl Fn(&TableCharge) -> bool) -> (usize, u64) {
    let c = db.table_charges();
    let sel: Vec<&TableCharge> = c.iter().filter(|c| keep(c)).collect();
    (sel.len(), sel.iter().map(|c| c.charge).sum())
}

fn held_resident_case(mode: Background) {
    let name = format!("limit 2: residents held, never demoted, then released ({mode:?})");
    let ctx_name = name.clone();
    watch(&name, Duration::from_secs(90), move |step| {
        let ctx = ctx_name.as_str();
        let fs = SimFs::new();
        step.at("L1 of 3,300,000 keys in 8 MiB tables, under a roomy metadata share");
        {
            let mut o = held_opts(Background::Manual);
            o.table_bytes = 8 << 20;
            o.metadata_limit = Some(256 * MIB);
            let db = open_ok(&fs, &o, ctx);
            for c in 0..HELD_L1 / 1_000 {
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
            db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
            db.compact_all()
                .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        }
        let o = held_opts(mode);
        let db = Arc::new(open_ok(&fs, &o, ctx));
        let shape = db.shape().tables;
        assert!(
            shape.first().copied().unwrap_or(0) == 0 && shape.get(1).copied().unwrap_or(0) > 0,
            "{ctx}: fixture: L1 only, {shape:?}"
        );
        step.at("a reader positioned in every L1 table");
        let mut its = Vec::new();
        for (level, t) in disk::tables(&fs) {
            if level != 1 {
                continue;
            }
            let mut it = db
                .iter(IterOptions::default())
                .unwrap_or_else(|e| panic!("{ctx}: iter: {e}"));
            it.seek(&t.smallest)
                .unwrap_or_else(|e| panic!("{ctx}: seek: {e}"));
            its.push(it);
        }
        let st0 = db.table_cache_stats();
        let (shells, _) = charges(&db, |c| c.form == TableForm::Shell);
        assert_eq!(
            shells, 0,
            "{ctx}: fixture: every L1 table loads Full: {st0:?}"
        );
        // A snapshot below every delete: GC drops nothing (§2.1 to §2.4), so
        // the carry is 049d's.
        let snap = db.snapshot();
        step.at("disjoint range deletes until a write is refused");
        let mut refused = None;
        for j in 0..20 * HELD_PER_L0 {
            let i = if j % 2 == 0 { j / 2 } else { 1_000_000 - j / 2 };
            if let Err(e) = ddel(&db, i) {
                refused = Some((j, "delete_range", e));
                break;
            }
            if j % HELD_PER_L0 == HELD_PER_L0 - 1
                && let Err(e) = db.flush()
            {
                refused = Some((j, "flush", e));
                break;
            }
        }
        let at_refusal = db.memory_usage();
        let st1 = db.table_cache_stats();
        let l0 = db.shape().tables.first().copied().unwrap_or(0);
        let (held_n, held) = charges(&db, |c| !c.pinned && c.form == TableForm::Full);
        eprintln!(
            "{ctx}: {} readers; refused {refused:?}; L0 {l0}; {at_refusal:?}; {st1:?}; \
             {held_n} unpinned Full residents of {held} B",
            its.len()
        );
        let Some((j, what, Error::OverBudget(msg))) = refused else {
            panic!("{ctx}: fixture: no refusal while the readers are held: {refused:?}");
        };
        assert!(
            at_refusal.carry_refusals >= 1 && l0 >= 8,
            "{ctx}: fixture: the refusal at delete {j} ({what}) is the L0 pick's: {} carries \
             refused, L0 {l0}",
            at_refusal.carry_refusals
        );
        assert!(
            msg.contains("transient"),
            "{ctx}: fixture: the refusal is a transient shortage (the carry fits the most a \
             carry can have): {msg:?}"
        );
        assert!(
            st1.demotions == st0.demotions
                && st1.shell_evictions == st0.shell_evictions
                && st1.evicted == st0.evicted,
            "{ctx}: fixture: a resident was demoted or evicted while the readers held it (the \
             limit is about residents never demoted): before {st0:?}, at the refusal {st1:?}"
        );
        let refusals = at_refusal.carry_refusals;
        step.at("the readers drop");
        drop(its);
        let gone = db.memory_usage();
        let unused = gone.metadata.limit.saturating_sub(gone.metadata.live);
        eprintln!("{ctx}: readers gone: {gone:?}; {unused} B unused");
        // The residents the readers held are idle now, and the carry's
        // borrow could evict them: with them, what it can borrow reaches its
        // cap (one background share less the flush term's range tombstone
        // part), so its room is the most a carry can have, which the
        // transient refusal's need fits.
        let rd = range_del_flush_bytes(MIB) - range_del_flush_bytes(256 << 10);
        let cap = gone.background.limit - rd;
        assert!(
            unused + held >= cap,
            "{ctx}: fixture: {held} B of idle unpinned Full residents ({held_n} tables) and \
             {unused} B unused do not reach the borrow cap ({cap} B): the test would not show \
             the counter's room"
        );

        step.at("a write after the readers left, with no compact() call");
        let w = match mode {
            Background::Manual => {
                let (tx, rx) = channel();
                let d = Arc::clone(&db);
                let writer = std::thread::spawn(move || {
                    let _ = tx.send(d.put(b"after", b"v"));
                });
                let mut steps = 0;
                for _ in 0..64 {
                    match db.run_background_once() {
                        Ok(true) => steps += 1,
                        Ok(false) => break,
                        Err(e) => panic!("{ctx}: run_background_once: {e}"),
                    }
                }
                step.at("the write after the background steps");
                let w = rx
                    .recv_timeout(Duration::from_secs(30))
                    .unwrap_or_else(|e| {
                        panic!(
                            "{ctx}: limit 2: the write after the readers left is still waiting \
                         after {steps} background steps ({e:?}); shape {:?}",
                            db.shape().tables
                        )
                    });
                writer.join().unwrap();
                w
            }
            _ => db.put(b"after", b"v"),
        };
        let done = db.memory_usage();
        eprintln!(
            "{ctx}: after the readers: put {w:?}; shape {:?}; {done:?}; {:?}",
            db.shape().tables,
            db.table_cache_stats()
        );
        w.unwrap_or_else(|e| {
            panic!(
                "{ctx}: limit 2: a write after the readers released their residents (idle now, \
                 so the carry's borrow can evict them) is still refused: the refusal must count \
                 a resident as room once its reader lets go (the held-bytes counter): {e}"
            )
        });
        let l0 = db.shape().tables.first().copied().unwrap_or(0);
        assert!(l0 < 8, "{ctx}: L0 still at its stop trigger: {l0} tables");
        assert_eq!(
            done.carry_refusals, refusals,
            "{ctx}: the retried pick was refused again; {done:?}"
        );
        gc::within_budget(&done, ctx);
        assert_eq!(
            db.get(b"after").unwrap().as_deref(),
            Some(&b"v"[..]),
            "{ctx}: the write after the readers"
        );
        for i in (0..HELD_L1).step_by(99_991) {
            assert_eq!(
                db.get(&bkey(i)).unwrap().as_deref(),
                Some(&b"v"[..]),
                "{ctx}: b{i:010}"
            );
        }
        for j in (0..j).step_by(997) {
            let i = if j % 2 == 0 { j / 2 } else { 1_000_000 - j / 2 };
            assert_eq!(db.get(&dkey(i, b'a')).unwrap(), None, "{ctx}: d{i:08}a");
        }
        drop(snap);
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

#[test]
fn large_carry_metadata_overrun_bounded() {
    let name = "L-C: a snapshot below 110,000 disjoint deletes, compact()";
    watch(name, Duration::from_secs(60), move |step| {
        let ctx = name;
        const N: u64 = 110_000;
        const SEED: u64 = 49_044;
        let mut o = Options::legacy_runs();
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
        let carried: u64 = db
            .range_del_stats()
            .tables
            .iter()
            .filter(|t| !before.contains(&t.number))
            .map(|t| u64::from(t.rd_fragments))
            .sum();
        let limit = after.metadata.limit;
        // 049d's M-B ruling (d): the borrow takes at most one background
        // share less the flush term's range tombstone part (0 at the derived
        // list cap of the defaults).
        let rd = range_del_flush_bytes(o.memtable_range_del_bytes)
            .saturating_sub(range_del_flush_bytes(256 << 10));
        let cap = after.background.limit - rd;
        eprintln!(
            "{ctx}: {} samples; metadata peak {} B (at {}) of {limit} B, borrow cap {cap} B; \
             total peak {} B (at {}); {carried} fragments carried; after {after:?}",
            peaks.samples, peaks.meta, peaks.meta_at, peaks.total, peaks.total_at
        );
        assert!(peaks.samples > 0, "{ctx}: fixture: no sample");
        assert!(
            carried >= N,
            "{ctx}: fixture: the outputs carry every fragment (a snapshot is held): {carried}"
        );
        assert!(
            peaks.meta <= limit + cap,
            "{ctx}: L-C: the metadata share held {} B (at {}), past its {limit} B limit plus \
             the carry's borrow cap ({cap} B)",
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

/// The bounds of delete `i`: `k{i:05}` padded with `a` to 100 bytes, the
/// end the same with its last byte `b`.
fn wide(i: u64) -> (Vec<u8>, Vec<u8>) {
    const BOUND: usize = 100;
    let mut s = format!("k{i:05}").into_bytes();
    s.resize(BOUND, b'a');
    let mut e = s.clone();
    e[BOUND - 1] = b'b';
    (s, e)
}

/// What one case of limit 4 saw.
struct SectionCase {
    /// The text of the refusal that ended the case (a write or flush
    /// behind a refused triggered pick, or `compact()`), if one did.
    refused: Option<String>,
    peaks: gc::Peaks,
    usage: gluon_storage::budget::MemoryUsage,
    /// Fragments in the tables after the case, and the largest section.
    carried: u64,
    biggest: u64,
    comp_term: u64,
}

/// One case of limit 4: a small compaction term (64 KiB tables, L0's
/// trigger 2 and stop 4), `table_range_del_bytes` at its largest (16 MiB),
/// the derived memtable list cap (so the flush term has no range
/// tombstone part to absorb an overrun), and a snapshot below `n`
/// disjoint deletes with 100-byte bounds (random order, seed 49_047),
/// flushed every `n / 10` (each flush's triggered L0 pick carries every
/// fragment so far into one L1 section), then `compact()`. Sampled at
/// every table create, append and sync (the sections' pages included). A
/// refused write, flush or `compact()` ends the case; it must be
/// `OverBudget`, and a refused `compact()` writes no table.
fn section_case(n: u64, step: &rdel_gc_util::Step, ctx: &str) -> SectionCase {
    const SEED: u64 = 49_047;
    let mut o = Options::legacy_runs();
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
    let every = n / 10;
    let fs = SimFs::new();
    let (db, probe) = open_probed(&fs, &o, ctx);
    let snap = db.snapshot();
    let over = |r: gluon_storage::Result<()>, what: &str| -> Option<String> {
        match r {
            Ok(()) => None,
            Err(Error::OverBudget(m)) => Some(m),
            Err(e) => panic!("{ctx}: {what}: {e}"),
        }
    };
    step.at("deletes, a flush (and its triggered L0 pick) every n / 10");
    probe.arm();
    let mut refused = None;
    let mut acked = 0;
    for (j, &i) in shuffled(n, SEED).iter().enumerate() {
        let (s, e) = wide(i);
        let r = db.delete_range(&s, Some(&e)).map(|_| ());
        refused = over(r, &format!("delete {j} (seed {SEED})"));
        if refused.is_some() {
            break;
        }
        acked += 1;
        if acked % every == 0 {
            refused = over(db.flush(), &format!("flush after delete {j}"));
            if refused.is_some() {
                break;
            }
        }
    }
    if refused.is_none() {
        let files: Vec<u64> = disk::tables(&fs).iter().map(|(_, t)| t.number).collect();
        step.at("compact()");
        refused = over(db.compact(), "compact()");
        if refused.is_some() {
            let now: Vec<u64> = disk::tables(&fs).iter().map(|(_, t)| t.number).collect();
            assert_eq!(
                now, files,
                "{ctx}: a refused compaction wrote or removed a table"
            );
        }
    }
    let peaks = probe.disarm();
    let usage = db.memory_usage();
    let stats = db.range_del_stats();
    let biggest = stats
        .tables
        .iter()
        .map(|t| t.section_bytes)
        .max()
        .unwrap_or(0);
    let carried: u64 = stats.tables.iter().map(|t| u64::from(t.rd_fragments)).sum();
    eprintln!(
        "{ctx}: {n} deletes, {acked} acknowledged; refused {refused:?}; compaction term \
         {comp_term} B; background peak {} B (at {}) of {} B; {} tables with fragments \
         ({carried} fragments), the largest section {biggest} B; {} samples; {usage:?}",
        peaks.bg,
        peaks.bg_at,
        usage.background.limit,
        stats.tables.len(),
        peaks.samples
    );
    // Reads go on whatever the carry did (no poison): every acknowledged
    // delete's start reads absent.
    let order = shuffled(n, SEED);
    for &i in order[..acked as usize].iter().step_by(97) {
        let (s, _) = wide(i);
        assert_eq!(db.get(&s).unwrap(), None, "{ctx}: the start of delete {i}");
    }
    drop(snap);
    SectionCase {
        refused,
        peaks,
        usage,
        carried,
        biggest,
        comp_term,
    }
}

/// Limit 4 (ruling 4, option (b)): 9,200 deletes, whose list and output
/// piece fit the carry's room (049d's admission) but whose section's
/// pages (about 1.94 MB) pass the output builder's term (about 1.77 MB).
/// On `main` the carry is admitted and the background share passes its
/// limit while the section is written. Under 049e the share stays within
/// its limit at every sample: the job either fits with the page buffer
/// admitted (every fragment carried) or is refused before any output
/// (`OverBudget`, counted, no poison).
#[test]
fn section_buffer_within_terms_at_min_compaction_term() {
    let name = "limit 4: a section past the builder's term at a small compaction term";
    watch(name, Duration::from_secs(60), move |step| {
        let ctx = name;
        const N: u64 = 9_200;
        let c = section_case(N, step, ctx);
        let u = c.usage;
        match &c.refused {
            None => {
                assert_eq!(
                    c.carried, N,
                    "{ctx}: every fragment carried (a snapshot holds them all)"
                );
                assert!(
                    c.biggest > c.comp_term || u.carry_refusals > 0,
                    "{ctx}: fixture: the section ({} B) passes the builder's term ({} B)",
                    c.biggest,
                    c.comp_term
                );
            }
            Some(msg) => assert!(
                u.carry_refusals > 0,
                "{ctx}: a refusal ({msg}) with no carry refused: {u:?}"
            ),
        }
        assert!(
            c.peaks.bg <= u.background.limit,
            "{ctx}: limit 4: the background share held {} B (at {}), over its {} B limit (the \
             section's page buffer outside the carry's admission)",
            c.peaks.bg,
            c.peaks.bg_at,
            u.background.limit
        );
        gc::within_budget(&u, ctx);
    });
}

/// Limit 4's control: 4,000 such deletes, whose list, piece and section
/// pages together fit the room easily. The carry must be admitted (the
/// page buffer counted, nothing refused) and every fragment carried, the
/// background share within its limit.
#[test]
fn section_buffer_control_fits() {
    let name = "limit 4 control: a section the room holds with its pages";
    watch(name, Duration::from_secs(60), move |step| {
        let ctx = name;
        const N: u64 = 4_000;
        let c = section_case(N, step, ctx);
        let u = c.usage;
        assert_eq!(c.refused, None, "{ctx}: refused");
        assert_eq!(u.carry_refusals, 0, "{ctx}: a carry was refused");
        assert_eq!(c.carried, N, "{ctx}: every fragment carried");
        assert!(
            c.peaks.bg <= u.background.limit,
            "{ctx}: the background share held {} B (at {}), over its {} B limit",
            c.peaks.bg,
            c.peaks.bg_at,
            u.background.limit
        );
        gc::within_budget(&u, ctx);
    });
}

// ---------------------------------------------------------------------------
// The D3 refusal under option B

/// §13.1: decision 3's refusal store; the whole-list carry is refused as
/// in 049d (counted, no poison), and its text no longer names 049e.
#[test]
fn carry_refusal_text_does_not_name_049e() {
    let name = "D3 under option B: the carry refusal's text";
    watch(name, Duration::from_secs(60), move |_| {
        let ctx = name;
        let fs = SimFs::new();
        let db = Arc::new(open_ok(
            &fs,
            &carry_cases::refusal_opts(Background::Manual),
            ctx,
        ));
        let mut m = rdel_e2e_util::model::Model::default();
        let snap = carry_cases::refusal_fixture(&db, &mut m, ctx);
        let before = db.memory_usage().carry_refusals;
        let r = db.compact();
        let Err(Error::OverBudget(msg)) = r else {
            panic!("{ctx}: compact() is refused (decision 3, option B): {r:?}")
        };
        assert!(
            db.memory_usage().carry_refusals > before,
            "{ctx}: the refusal is counted"
        );
        db.put(b"after", b"v")
            .unwrap_or_else(|e| panic!("{ctx}: not poisoned: {e}"));
        assert!(
            !msg.contains("049e"),
            "{ctx}: the refusal's text still names 049e: {msg:?}"
        );
        drop(snap);
    });
}
