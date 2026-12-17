//! Slice 059b §4 test 8 (`the design notes`):
//! **planted-bug canaries**. Each planted bug
//! (`gluon_storage::page::canary::Canary`) must fail its named test
//! (`isolate_util::named`), and each named test must pass with nothing
//! planted. Compiled only with the cfg `gluon_canary`:
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test isolate_canary
//! ```
//!
//! | Canary | Planted bug | Named test |
//! |---|---|---|
//! | `IsolatePoisons` | a `Corruption` read from an input poisons the store (today's behaviour) | `poc_compact_all_isolates` (test 1) |
//! | `RefusalBusyLoops` | the compaction worker retries a refused pick at once, counting each refusal, while nothing changes | `threads_stop_refuses` (test 2) |
//! | `KeepsFailedOutputs` | a failed job leaves its outputs on disk | `failed_job_leaves_no_output` (test 5) |
//!
//! Red commit: the three variants do not exist yet. The implementation
//! adds them to `page::canary::Canary` (and its non-canary twin), as
//! slices 049e, 054 and 055 did; `page.rs` is outside this slice's owned
//! files, so the maintainer rules where they live. A planted bug applies
//! to the planting thread; test 2 runs `Background::Threads` on a thread
//! of its own (`isolate_util::guarded` re-plants the caller's canary
//! there), so **the store's worker threads must take the canary planted on
//! the thread that opened the store**, or `RefusalBusyLoops` cannot reach
//! the worker.

#![cfg(gluon_canary)]

mod audit_util;
mod bg_util;
mod isolate_util;
mod verify_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary::{self, Canary};

use isolate_util::named;

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

fn passes(f: &dyn Fn()) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(()) => Ok(()),
        Err(e) => Err(panic_text(e.as_ref())),
    }
}

#[track_caller]
fn canary(c: Canary, name: &str, f: &dyn Fn()) {
    canary::plant(None);
    if let Err(e) = passes(f) {
        panic!("{name}: must pass with nothing planted, failed: {e}");
    }
    canary::plant(Some(c));
    let r = passes(f);
    canary::plant(None);
    match r {
        Err(e) => eprintln!("{c:?} caught by {name}: {e}"),
        Ok(()) => panic!("{c:?}: {name} passed with the bug planted"),
    }
}

#[test]
fn isolate_poisons() {
    canary(
        Canary::IsolatePoisons,
        "poc_compact_all_isolates",
        &named::poc_compact_all_isolates,
    );
}

#[test]
fn refusal_busy_loops() {
    canary(
        Canary::RefusalBusyLoops,
        "threads_stop_refuses",
        &named::threads_stop_refuses,
    );
}

#[test]
fn keeps_failed_outputs() {
    canary(
        Canary::KeepsFailedOutputs,
        "failed_job_leaves_no_output",
        &named::failed_job_leaves_no_output,
    );
}
