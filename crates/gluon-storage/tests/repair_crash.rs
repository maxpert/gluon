//! Slice 059c §4 test 6 (`the design notes`): crash
//! safety of the install order (§2.6).
//!
//! The store: the fixture (`repair_util`) with the middle key page of an
//! L1 table damaged, so the old store and the repaired one differ. A
//! reference repair of a copy, without a crash, records its file-system
//! events (`bg_util::HookFs`) and its mutating operation count
//! (`repair_util::named::crash_base`).
//!
//! - [`crash_at_each_install_step`]: a power cut just before and just
//!   after each step of the install order found in the reference's events
//!   (first output table created; the outputs' directory sync; the new WAL
//!   segment and manifest created; `CURRENT.tmp` created; the rename onto
//!   `CURRENT`, which must exist; the commit's directory sync; the first
//!   and the middle move to `lost/`; the last operation), each followed by
//!   a `PowerLoss` and a `Process` crash.
//! - [`crash_cycles`]: per seed, up to three cycles of a repair cut after
//!   a seeded number of operations (below what a repair of the image
//!   takes), a seeded crash kind, and the checks.
//!
//! After each crash (`repair_util::named::check_crashed`): `Db::open`
//! succeeds and gives the old store (the original tables) or a repaired
//! one (one level, every number above the originals'); every key outside
//! the damaged page reads the model; every original table is in the
//! directory or in `lost/`, never gone. A store still old after its
//! cycles is repaired once more without a crash: the result (counts,
//! ranges, WAL, `last_seq`) is the reference's, and the store is the
//! repaired one.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 8; Small is at most 20),
//! `GLUON_CRASH_SEED=n` replays one. Every failure names its seed or its
//! step.
//!
//! Slice CC (IL9+IL10 minor 7): `GLUON_CRASH_ILV=<max_back>` builds the
//! fixture and repairs under `Interleaved { max_back }`
//! (`repair_util::crash_ilv_layout`), so the same steps and cycles crash
//! repairs of ILV tables (their 16 pages behind, carried pages and the
//! `owned` buffer); unset, `Runs`, as before. Packed tables are crashed by
//! `tests/cc_repair.rs`.

mod audit_util;
mod bg_util;
mod repair_util;
mod verify_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use repair_util::named::{crash_base, crash_run};
use repair_util::{panic_text, seeds};

const DEFAULT_SEEDS: u64 = 8;
const CYCLES: u32 = 3;

#[test]
fn crash_at_each_install_step() {
    repair_util::named::crash_at_each_install_step();
}

#[test]
fn crash_cycles() {
    let b = crash_base();
    let mut failed = Vec::new();
    for seed in seeds(DEFAULT_SEEDS) {
        let r = catch_unwind(AssertUnwindSafe(|| {
            crash_run(&b, None, None, seed, CYCLES, &format!("seed {seed}"));
        }));
        if let Err(p) = r {
            eprintln!("seed {seed} FAILED: {}", panic_text(p.as_ref()));
            failed.push(seed);
        }
    }
    assert!(
        failed.is_empty(),
        "failing seeds {failed:?} (replay one with GLUON_CRASH_SEED=n)"
    );
}
