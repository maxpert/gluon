//! **Each planted bug must fail a named test.** Compiled only with the cfg
//! `gluon_canary`; a planted bug applies to the planting thread only, and the
//! named tests carry it to the threads they spawn (`wired_util::on_threads`):
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   cargo test -p gluon-storage --release --test wired_frames_canary
//! ```
//!
//! | Planted bug | Named tests |
//! |---|---|
//! | `page::ArenaDoubleHandout`: a frame given back to the arena goes onto its free list twice | `gets_through_cached_index_pages`; `concurrent_reads_through_arena_frames_match_the_model` |
//!
//! A `get` of a table takes one frame of the arena, for the first page of the
//! frame it reads, and lets it go: with one thread no two are out. The cache keeps the
//! index pages of a table held without its metadata, each in a frame of the arena, so
//! there one thread is enough.
//!
//! `gluon-sys` has no canary enum, so the canary is `page::Canary`'s; the
//! engine plants it on its arena through the `gluon_canary`-only hook
//! `gluon_sys::WiredFrames::plant_double_handout`, which `gluon-sys`'s own
//! `tests/wired_frames_canary.rs` plants directly on the arena's concurrency
//! test.

#![cfg(gluon_canary)]

mod g3c_util;
mod g4_util;
mod meta_util;
mod wired_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary::{Canary, plant};

use g3c_util::panic_text;
use meta_util::{Cache, Share, get_ok, uniform};

fn passes(f: &dyn Fn()) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(()) => Ok(()),
        Err(e) => Err(panic_text(e.as_ref())),
    }
}

#[track_caller]
fn canary(c: Canary, name: &str, f: &dyn Fn()) {
    plant(None);
    if let Err(e) = passes(f) {
        panic!("{name}: must pass with nothing planted, failed: {e}");
    }
    plant(Some(c));
    let got = passes(f);
    plant(None);
    assert!(
        got.is_err(),
        "canary {c:?}: the planted bug must fail {name}, but it passed"
    );
}

/// Gets of a store whose tables are all held without their metadata, through a cache too
/// small for the index pages, so that their frames go back to the arena and out again.
fn gets_through_cached_index_pages() {
    let s = meta_util::long();
    let (db, _fs) = s.open(Share::ShellsOnly, Cache::Cold);
    for i in uniform(s, 0xF, 6_000) {
        get_ok(s, &db, i, "cached index pages");
    }
    let st = db.table_cache_stats();
    assert!(st.meta_page_reads > 0, "no index page read: {st:?}");
}

#[test]
fn canary_arena_double_handout_index_pages() {
    canary(
        Canary::ArenaDoubleHandout,
        "gets_through_cached_index_pages",
        &gets_through_cached_index_pages,
    );
}

#[test]
fn canary_arena_double_handout_threads() {
    canary(
        Canary::ArenaDoubleHandout,
        "concurrent_reads_through_arena_frames_match_the_model",
        &|| wired_util::concurrent_reads_case(0),
    );
}
