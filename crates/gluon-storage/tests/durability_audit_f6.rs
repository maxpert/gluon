//! Slice 030, F6 and G12 (`the design notes`):
//! `lost/` must not grow without bound across crash loops.
//!
//! A log larger than the memory budget's share is reopened under small
//! options, so the open's replay flushes L0 tables (slice 028). Each of 20
//! cycles dies at the start of step 8 (the `MANIFEST-*` create), after the
//! replay's tables are synced with their directory entries: a process crash
//! or a power loss. Each next open finds those tables unreferenced and
//! replays the same log into tables with the same entries.
//!
//! Then a clean open. The fix: "Open moves a table to `lost/` only if no
//! file with the same content hash is already there ... `lost/` then grows
//! at most once per distinct table." So `lost/` must hold no two tables
//! with the same content, and no more tables than one replay writes.
//!
//! Spec ambiguity (reported): a table's footer holds its file number
//! (`0x30`), and each cycle's replay allocates new numbers (open's
//! `next_file` is above every number present, `lost/` included). Two
//! replays of the same log therefore never give byte-identical files: a
//! hash of the whole file never matches, and the bound above needs a hash
//! that leaves out the footer's number and checksum. These tests compare
//! tables that way (`audit_util::table_content`).

mod audit_util;
mod bg_util;

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::Path;
use std::sync::Arc;

use audit_util::{is_table, names, table_content};
use bg_util::{Ev, HookFs, is_manifest};
use gluon_storage::budget::{MIN_MEMORY_BUDGET, MIN_METADATA_BYTES, background_reserve};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

const DIR: &str = "/db";
const CYCLES: u64 = 20;
type Model = BTreeMap<Vec<u8>, Vec<u8>>;

/// The first session: large memtables, nothing flushed (as
/// `tests/memory_budget_replay.rs`).
fn big() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 8 << 20;
    o.max_imms = 2;
    o.wal_segment_bytes = 1 << 20;
    o.block_bytes = 4096;
    o.table_bytes = 4 << 20;
    o.block_cache_bytes = 0;
    o.background = Background::Manual;
    o
}

/// Reopen options whose replay must flush: 64 KiB memtables and a block
/// cache that leaves metadata its 16 MiB floor.
fn small() -> Options {
    let mut o = big();
    o.memtable_bytes = 64 << 10;
    o.max_imms = 1;
    o.memory_budget = MIN_MEMORY_BUDGET;
    o.block_cache_bytes = MIN_MEMORY_BUDGET
        - (128 << 10)
        - background_reserve(&o)
        - gluon_storage::budget::decoder_pool_bytes(&o)
        - MIN_METADATA_BYTES;
    o
}

fn open(fs: Arc<dyn Fs>, o: Options) -> gluon_storage::Result<Db> {
    Db::open(fs, Path::new(DIR), o)
}

/// About 20 MiB of writes, all in the log, then a clean close.
fn big_log() -> (SimFs, Model) {
    let fs = SimFs::new();
    let o = big();
    let db = open(Arc::new(fs.clone()), o.clone()).unwrap();
    let goal = 2 * o.memtable_bytes as u64 + (4 << 20);
    let mut m = Model::new();
    let mut i = 0u64;
    while db.shape().imms < 2 || db.memory_usage().memtables.live < goal {
        let mut b = WriteBatch::new();
        for _ in 0..16 {
            let k = format!("key{:08}", i % 150_000).into_bytes();
            let v = format!("v{i}-").repeat(1 + (i % 7) as usize).into_bytes();
            b.put(&k, &v);
            m.insert(k, v);
            i += 1;
        }
        db.write(&b, false).unwrap();
    }
    db.close().unwrap();
    (fs, m)
}

/// Opens `sim` and cuts power as step 8 creates the new manifest. Returns
/// how many tables were in the store directory at the cut.
fn open_dying_at_the_manifest(sim: &SimFs) -> usize {
    let hook = HookFs::over(sim);
    let cut = sim.clone();
    hook.set_hook(move |ev| match ev {
        Ev::Create(p) if is_manifest(p) => {
            cut.cut_power();
            Err(io::Error::other("power cut at the manifest create"))
        }
        _ => Ok(()),
    });
    let r = open(hook.clone(), small());
    assert!(r.is_err(), "the open must die at its manifest create");
    assert!(sim.is_powered_off());
    // The powered-off file system lists nothing; a fork sees its state.
    names(&sim.fork(), Path::new(DIR))
        .iter()
        .filter(|n| is_table(Path::new(n)))
        .count()
}

/// G12: 20 crash-in-open cycles of a flushing replay, then a clean open:
/// `lost/` holds each distinct table at most once, and no more tables than
/// one replay writes.
#[test]
fn f6_lost_found_is_bounded_across_crash_loops_in_a_flushing_open() {
    let (base, model) = big_log();
    // How many tables one replay writes.
    let probe = base.fork();
    let per_replay = open_dying_at_the_manifest(&probe);
    assert!(per_replay > 0, "fixture: the replay flushed no table");

    let mut sim = base;
    let mut rng = SimRng::new(0x0F6);
    for c in 0..CYCLES {
        open_dying_at_the_manifest(&sim);
        let kind = if c % 2 == 0 {
            CrashKind::Process
        } else {
            CrashKind::PowerLoss
        };
        sim = sim.crash(kind, &mut rng);
    }
    let db = open(Arc::new(sim.clone()), small()).expect("clean open after the crash loop");
    let lost = Path::new(DIR).join("lost");
    let lost_tables: Vec<String> = names(&sim, &lost)
        .into_iter()
        .filter(|n| n.contains(".gtb"))
        .collect();
    let mut by_content: BTreeMap<Vec<u8>, Vec<String>> = BTreeMap::new();
    for n in &lost_tables {
        let b = sim.read_all(&lost.join(n)).unwrap();
        by_content
            .entry(table_content(&b))
            .or_default()
            .push(n.clone());
    }
    let dups: Vec<&Vec<String>> = by_content.values().filter(|v| v.len() > 1).collect();
    assert!(
        dups.is_empty() && lost_tables.len() <= per_replay,
        "after {CYCLES} crash-in-open cycles lost/ holds {} tables ({} distinct; one replay \
         writes {per_replay}); duplicated contents: {} groups, first {:?}",
        lost_tables.len(),
        by_content.len(),
        dups.len(),
        dups.first()
    );

    // Nothing was lost on the way, and the open reported what it moved.
    let got = db.scan(b"", None, usize::MAX).unwrap();
    assert_eq!(got.len(), model.len(), "the store holds every write");
    let reported: BTreeSet<String> = db.lost_files().into_iter().collect();
    for n in &lost_tables {
        assert!(reported.contains(n), "lost/{n} not in lost_files()");
    }
}
