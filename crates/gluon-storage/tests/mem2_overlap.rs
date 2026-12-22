//! Slice MEM-2, acceptance 1, **parts A and B together**: a flush and a
//! compaction of only large values at the same time stay within the
//! background share, and every charge together within `memory_budget`; the
//! real heap too, within [`ALLOWANCE`]
//! (`the design notes`).
//!
//! Neither part turns these green alone: today each job holds its whole
//! large region.
//!
//! # The overlap
//!
//! No timing. The store is `Background::Manual`, so each job runs on a
//! thread of the test's. The flush is held at the second append to its
//! table, inside `finish` (today the first append is the group region and
//! the second the whole large region); then the compaction is started and
//! held at the second append to its first output; the ledger is read with
//! both held. Then one runs to its end while the other stays held, then the
//! other. So one job at a time moves, and each of its file operations
//! samples the ledger and the heap together ([`mem2_util::Watch`]). The
//! memtables share is full meanwhile (two sealed memtables and a full one).
//!
//! # The heap
//!
//! At each sample the live heap is at most what the ledger accounts for:
//! every share's live bytes, with the background share counted at its limit
//! (its reserve covers the jobs' file and read buffers, which no builder
//! charges), plus [`ALLOWANCE`]. And at **every allocation** the live heap
//! is at most the budget plus [`ALLOWANCE`].

mod bg_util;
mod mem2_util;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::Duration;

use bg_util::{Ev, Gate, HookFs, OpenOnDrop};
use gluon_storage::Options;
use gluon_storage::db::Background;
use gluon_storage::fs::StdFs;
use mem2_util::*;

#[global_allocator]
static HEAP: heap::Counting = heap::Counting;

static SERIAL: Mutex<()> = Mutex::new(());

/// Heap no share accounts for: the test's model, the harness, thread
/// handles, and the engine's small structures.
const ALLOWANCE: i64 = 4 << 20;

/// A hang guard only.
const HANG: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Ends {
    FlushFirst,
    CompactionFirst,
}

/// The appends to each `build-` file, in the order the files were created:
/// the flush's table, then the compaction's outputs.
#[derive(Default)]
struct Builds {
    order: Vec<PathBuf>,
    appends: BTreeMap<PathBuf, u32>,
}

fn overlap(name: &str, o: &Options, load: &mut Load, longest: usize, ends: Ends) {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let ctx = format!("{name}, {ends:?}");
    let dir = Scratch::new(name);
    let heap_base = heap::live();
    let fs = HookFs::new(Arc::new(StdFs));
    let db = open(&fs, &dir.db(), o);

    // L0 at its trigger, `max_imms` sealed memtables, and the memtable
    // filled until the next value might not fit the share.
    load.fill_l0(&db, o.l0_compaction_trigger);
    while db.shape().imms < o.max_imms {
        load.put(&db);
    }
    let room = |db: &gluon_storage::Db| {
        let m = db.memory_usage().memtables;
        m.live + longest as u64 + 4096 <= m.limit
    };
    while room(&db) {
        load.put(&db);
    }

    let gates = [Gate::new(), Gate::new()];
    let builds = Mutex::new(Builds::default());
    let w = Watch::new(&db, heap_base);
    let held = gates.clone();
    heap::reset_peak();
    w.arm(&fs, move |ev| {
        let at = {
            let mut b = builds.lock().unwrap_or_else(PoisonError::into_inner);
            match ev {
                Ev::Create(p) if is_build(p) => {
                    b.order.push(p.to_path_buf());
                    None
                }
                Ev::Append { path, .. } if is_build(path) => {
                    let n = b.appends.entry(path.to_path_buf()).or_default();
                    *n += 1;
                    let second = *n == 2;
                    let job = b.order.iter().position(|p| p == path);
                    job.filter(|&j| second && j < 2)
                }
                _ => None,
            }
        };
        if let Some(job) = at {
            held[job].pass();
        }
        Ok(())
    });

    thread::scope(|s| {
        // On a failed assertion the gates open, so the scope can join.
        let _open = gates.clone().map(OpenOnDrop);
        let step = || db.run_background_once().expect("a background step");
        let flush = s.spawn(step);
        assert!(
            gates[0].wait_waiters(1, HANG),
            "{ctx}: the flush never reached its second append"
        );
        let compaction = s.spawn(step);
        assert!(
            gates[1].wait_waiters(1, HANG),
            "{ctx}: the compaction never reached its first output's second append"
        );
        w.sample();
        let both = db.memory_usage();
        println!(
            "{ctx}: both held: background {:.1} MiB, all charges {:.1} MiB",
            mib(both.background.live),
            mib(charged(&both))
        );
        let mut jobs = [(&gates[0], flush), (&gates[1], compaction)];
        if ends == Ends::CompactionFirst {
            jobs.reverse();
        }
        for (gate, job) in jobs {
            gate.open();
            assert!(
                job.join().expect("a step panicked"),
                "{ctx}: a step was due"
            );
        }
    });
    fs.clear_hook();
    let (p, heap_peak, u) = (w.peaks(), heap::peak() - heap_base, db.memory_usage());
    let s = db.shape();
    assert_eq!(
        (s.imms, s.tables[0]),
        (o.max_imms - 1, 1),
        "{ctx}: fixture: one flush and one compaction of L0; {s:?}"
    );
    println!(
        "{ctx}: {} samples: background peak {:.1} MiB (limit {:.1}), all charges {:.1} MiB \
         (budget {:.0}), heap {:.1} MiB, {:.1} MiB of it unaccounted for",
        p.samples,
        mib(p.background),
        mib(u.background.limit),
        mib(p.charged),
        mib(u.budget),
        heap_peak as f64 / MIB as f64,
        p.heap_uncharged as f64 / MIB as f64
    );
    let mut wrong = Vec::new();
    if p.background > u.background.limit {
        wrong.push(format!(
            "background.live reached {} B, above its limit of {} B",
            p.background, u.background.limit
        ));
    }
    if p.charged > u.budget {
        wrong.push(format!(
            "the shares together reached {} B, above the budget of {} B",
            p.charged, u.budget
        ));
    }
    if p.heap_uncharged > ALLOWANCE {
        wrong.push(format!(
            "the heap held {} B that no share accounts for, {ALLOWANCE} B allowed",
            p.heap_uncharged
        ));
    }
    if heap_peak > u.budget as i64 + ALLOWANCE {
        wrong.push(format!(
            "the heap reached {heap_peak} B, above the budget of {} B and {ALLOWANCE} B",
            u.budget
        ));
    }
    check_gets(&db, &load.model, &ctx);
    close(db, &ctx);
    assert!(wrong.is_empty(), "{ctx}: {}", wrong.join("; "));
}

/// 8 MiB memtables and tables against a share of about 6 MiB, in both
/// orders.
#[test]
fn flush_and_compaction_overlap_within_the_budget() {
    const LONGEST: usize = 700 << 10;
    for (seed, ends) in [(5, Ends::FlushFirst), (6, Ends::CompactionFirst)] {
        let mut load = Load::new(seed, 60, (100 << 10, LONGEST));
        overlap("scaled", &opts(), &mut load, LONGEST, ends);
    }
}

/// `Options::default()` but `Manual`, and values of 100 KiB to 1 MiB as in
/// the proof of concept (`baselines/mem2-poc-2026-12-22`).
#[test]
fn flush_and_compaction_overlap_within_the_budget_at_the_defaults() {
    const LONGEST: usize = 1 << 20;
    let mut o = Options::default();
    o.background = Background::Manual;
    o.reserve_bytes = Some(0);
    let mut load = Load::new(7, 700, (100 << 10, LONGEST));
    overlap("defaults", &o, &mut load, LONGEST, Ends::CompactionFirst);
}
