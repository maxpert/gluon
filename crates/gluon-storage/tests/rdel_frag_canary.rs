//! Slice 049b, acceptance §4.6: **canaries**. Each planted bug
//! (`page::canary::Canary`) must fail its named test, and each named test
//! must pass with nothing planted. Compiled only with the cfg
//! `gluon_canary`; a planted bug applies to the planting thread, and every
//! named test runs on it:
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test rdel_frag_canary
//! ```
//!
//! | Canary | Planted bug | Named test (`rdel_util::named`) |
//! |---|---|---|
//! | `SingleSeqFragment` | `insert` keeps only the newest sequence of a fragment | `snapshot_reads_nested_tombstones` |
//! | `PruneInMemtable` | `MemFrags::insert` prunes the lists of the leaves it rewrites to their newest sequence | `old_reader_keeps_its_answer` |
//! | `InclusiveEnd` | `cover` treats `end` as inclusive | `cover_at_end_is_zero` |

#![cfg(gluon_canary)]

mod rdel_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary::{self, Canary};

use rdel_util::named;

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
fn single_seq_fragment() {
    canary(
        Canary::SingleSeqFragment,
        "snapshot_reads_nested_tombstones",
        &named::snapshot_reads_nested_tombstones,
    );
}

#[test]
fn prune_in_memtable() {
    canary(
        Canary::PruneInMemtable,
        "old_reader_keeps_its_answer",
        &named::old_reader_keeps_its_answer,
    );
}

#[test]
fn inclusive_end() {
    canary(
        Canary::InclusiveEnd,
        "cover_at_end_is_zero",
        &named::cover_at_end_is_zero,
    );
}
