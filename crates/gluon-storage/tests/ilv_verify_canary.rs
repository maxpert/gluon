//! Slices IL9+IL10 (design 06 revision 7, §I.8): the planted-bug canaries
//! of verify, repair and the builder's I6 check on ILV tables. Each
//! planted bug must make its named test fail; with nothing planted the
//! named test must pass (so a red build fails here too). A planted bug
//! applies to the planting thread only: verify and repair run on it (the
//! stores use `Background::Inline`).
//!
//! ```sh
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   scripts/heavy cargo test -p gluon-storage --release --test ilv_verify_canary
//! ```
//!
//! Slice 059's verify canaries on their ILV forms (the runs forms stay in
//! `tests/verify_canary.rs`, which must keep failing them on runs tables):
//!
//! | Planted bug (`verify::canary`) | Named test (`tests/ilv_verify_util/named.rs`) |
//! |---|---|
//! | `SkipsRunPages` | `ilv_run_page_flip` (a value page of the stream) |
//! | `SkipsValuePages` | `ilv_value_page_flip` (the large region) |
//! | `SkipsFilterPages` | `ilv_filter_flip` |
//! | `SkipsIndexPages` | `ilv_index_flip` |
//! | `SkipsRangeDelPages` | `ilv_range_del_flip` |
//! | `StopsAtFirst` | `ilv_every_table_flip_reported` |
//!
//! The ILV checks:
//!
//! | Planted bug | Named test |
//! |---|---|
//! | A shared page compared with its first sharer only (`IlvComparesFirstSharer`) | `last_sharer_wrong` at 5 and 3 sharers |
//! | No stream walk (`IlvSkipsStreamWalk`) | `plant_i6`, `plant_i7` |
//! | No M7 (`IlvSkipsMapCanonical`) | `plant_m7` |
//! | A shared page hashed once per sharer (`IlvHashesPerSharer`) | `clean_hashed_once` |
//! | Repair's window without the 16 pages behind (`page::canary::IlvRepairNoBackWindow`) | `window_over_budget` |
//! | Repair salvages an out-of-line value unhashed (`page::canary::IlvRepairSkipsRhash`) | `repair_damaged_page` at pages 1, 2, 7 |
//!
//! Deferred from IL3+IL4 (a), the builder's I6 check (§I.4.1 step 7): with
//! `page::canary::IlvBuilderStreamGap` planted (the builder leaves a
//! one-byte gap before a continued range), building the shared fixture's
//! entries must fail with a checked error that poisons the builder (a
//! later call fails too), and no table is finished; with nothing planted
//! the same entries build the reference table.

#![cfg(gluon_canary)]

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_read_util;
mod ilv_util;
mod ilv_verify_util;
mod verify_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use gluon_storage::page::canary as pc;
use gluon_storage::verify::canary as vc;

use ilv_verify_util::named;
use ilv_verify_util::*;

fn passes(f: &dyn Fn()) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(()) => Ok(()),
        Err(e) => Err(g1_util::panic_text(e.as_ref())),
    }
}

#[track_caller]
fn verify_canary(c: vc::Canary, name: &str, f: &dyn Fn()) {
    vc::plant(None);
    if let Err(e) = passes(f) {
        panic!("{name}: must pass with nothing planted, failed: {e}");
    }
    vc::plant(Some(c));
    let got = passes(f);
    vc::plant(None);
    assert!(
        got.is_err(),
        "canary {c:?}: the planted bug must fail {name}, but it passed"
    );
}

#[track_caller]
fn page_canary(c: pc::Canary, name: &str, f: &dyn Fn()) {
    pc::plant(None);
    if let Err(e) = passes(f) {
        panic!("{name}: must pass with nothing planted, failed: {e}");
    }
    pc::plant(Some(c));
    let got = passes(f);
    pc::plant(None);
    assert!(
        got.is_err(),
        "canary {c:?}: the planted bug must fail {name}, but it passed"
    );
}

// ───────────────────────── slice 059's canaries, ILV forms ─────────────────────────

#[test]
fn skips_run_pages_on_ilv() {
    verify_canary(
        vc::Canary::SkipsRunPages,
        "ilv_run_page_flip",
        &named::ilv_run_page_flip,
    );
}

#[test]
fn skips_value_pages_on_ilv() {
    verify_canary(
        vc::Canary::SkipsValuePages,
        "ilv_value_page_flip",
        &named::ilv_value_page_flip,
    );
}

#[test]
fn skips_filter_pages_on_ilv() {
    verify_canary(
        vc::Canary::SkipsFilterPages,
        "ilv_filter_flip",
        &named::ilv_filter_flip,
    );
}

#[test]
fn skips_index_pages_on_ilv() {
    verify_canary(
        vc::Canary::SkipsIndexPages,
        "ilv_index_flip",
        &named::ilv_index_flip,
    );
}

#[test]
fn skips_range_del_pages_on_ilv() {
    verify_canary(
        vc::Canary::SkipsRangeDelPages,
        "ilv_range_del_flip",
        &named::ilv_range_del_flip,
    );
}

#[test]
fn stops_at_first_on_ilv() {
    verify_canary(
        vc::Canary::StopsAtFirst,
        "ilv_every_table_flip_reported",
        &named::ilv_every_table_flip_reported,
    );
}

// ───────────────────────── the ILV checks ─────────────────────────

#[test]
fn compares_first_sharer_only() {
    verify_canary(
        vc::Canary::IlvComparesFirstSharer,
        "last_sharer_wrong(5 sharers)",
        &|| named::last_sharer_wrong(PAGE_5),
    );
    verify_canary(
        vc::Canary::IlvComparesFirstSharer,
        "last_sharer_wrong(3 sharers)",
        &|| named::last_sharer_wrong(PAGE_3),
    );
}

#[test]
fn skips_stream_walk() {
    verify_canary(vc::Canary::IlvSkipsStreamWalk, "plant_i6", &named::plant_i6);
    verify_canary(vc::Canary::IlvSkipsStreamWalk, "plant_i7", &named::plant_i7);
}

#[test]
fn skips_map_canonical() {
    verify_canary(
        vc::Canary::IlvSkipsMapCanonical,
        "plant_m7",
        &named::plant_m7,
    );
}

#[test]
fn hashes_per_sharer() {
    verify_canary(
        vc::Canary::IlvHashesPerSharer,
        "clean_hashed_once",
        &named::clean_hashed_once,
    );
}

#[test]
fn repair_no_back_window() {
    page_canary(
        pc::Canary::IlvRepairNoBackWindow,
        "window_over_budget",
        &named::window_over_budget,
    );
}

#[test]
fn repair_skips_rhash() {
    for p in [OWN_PAGE, PAGE_5, PAGE_3] {
        page_canary(
            pc::Canary::IlvRepairSkipsRhash,
            &format!("repair_damaged_page({p})"),
            &|| named::repair_damaged_page(p),
        );
    }
}

// ───────────────────────── deferred (a): the builder's I6 check ─────────────────────────

/// Builds `ins` under `rc` with the bug `c` planted (or none): the first
/// error from `add` or `finish`, and whether a later call failed too.
fn build(ins: &[In], rc: &RefCfg, c: Option<pc::Canary>) -> Result<Vec<PageBuf>, (String, bool)> {
    pc::plant(c);
    let r = (|| {
        let mut b = Table2Builder::new(MemSink::default(), rc.table_options(), ID)
            .map_err(|e| (format!("new: {e}"), false))?;
        for (i, e) in ins.iter().enumerate() {
            if let Err(err) = b.add(&e.key, e.seq, e.kind, &e.value) {
                // Poisoned: a later add fails too.
                let later = b
                    .add(b"zzzz/after-the-error", 1, Kind::Value, b"v")
                    .is_err();
                return Err((format!("add {i}: {err}"), later));
            }
        }
        b.finish()
            .map(|(sink, _)| sink.pages)
            .map_err(|e| (format!("finish: {e}"), true))
    })();
    pc::plant(None);
    r
}

#[test]
fn builder_checks_i6() {
    let ins = shared_ins();
    let rc = RefCfg::new(0, u32::from(MAX_BACK));
    let clean = build(&ins, &rc, None)
        .unwrap_or_else(|(e, _)| panic!("nothing planted: the build failed: {e}"));
    assert_same(&clean, &ref_ilv(&ins, &rc), "nothing planted");
    match build(&ins, &rc, Some(pc::Canary::IlvBuilderStreamGap)) {
        Ok(pages) => panic!(
            "IlvBuilderStreamGap: the builder finished a table with a gap in its stream \
             ({} pages; the reference reader says {:?})",
            pages.len(),
            ref_read(&pages, ID.seed(), None).err()
        ),
        Err((e, poisoned)) => {
            assert!(
                e.contains("I6"),
                "IlvBuilderStreamGap: the checked error must name I6: {e}"
            );
            assert!(
                poisoned,
                "IlvBuilderStreamGap: the error must poison the builder ({e})"
            );
        }
    }
}
