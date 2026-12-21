//! Slice IL3 (design 06 revision 7, §I.2.2, §I.4.1, §I.4.3, §I.6, §I.8):
//! the ILV builder's eager `max_back` close and memory (B1), its page
//! buffer's exact capacity, the entry-free table (P2), and the option
//! `value_layout` with its validation.
//!
//! The B1 tests observe the eager close at the sink (a sink that records
//! every `append_pages` call): a builder that keeps the partial page open
//! (the POC's lazy close) holds every page behind it, which the bounds
//! here do not allow at any `max_back` tested. Bodies in
//! `tests/ilv_util/named.rs` (the canaries plant bugs under them).

mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_util;

use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::SimFs;
use gluon_storage::page::{BuilderConfig, GroupBuilder, ILV_BACK_MAX, ValueLayout};
use gluon_storage::range_del::FragListBuilder;
use gluon_storage::table2::{MemSink, Table2Builder, Table2Options};
use gluon_storage::{Db, Error, Options};
use ilv_util::named;

// ───────────────────────────── B1 ─────────────────────────────

#[test]
fn adversarial_memory_max_back_1() {
    named::adversarial_memory(1);
}

#[test]
fn adversarial_memory_max_back_4() {
    named::adversarial_memory(4);
}

#[test]
fn adversarial_memory_max_back_16() {
    named::adversarial_memory(16);
}

#[test]
fn page_buffer_capacity_max_back_1() {
    named::capacity(1);
}

#[test]
fn page_buffer_capacity_max_back_4() {
    named::capacity(4);
}

#[test]
fn page_buffer_capacity_max_back_16() {
    named::capacity(16);
}

// ───────────────────────────── P2 ─────────────────────────────

fn tombstones_only(layout: ValueLayout) -> Vec<gluon_storage::page::PageBuf> {
    let mut l = FragListBuilder::with_capacity(2, 3, 12);
    l.push(b"a050", Some(b"a060"), &[900, 800]).expect("push");
    l.push(b"b000", None, &[950]).expect("push");
    let o = Table2Options {
        groups: BuilderConfig {
            value_layout: layout,
            ..BuilderConfig::default()
        },
        ..Table2Options::default()
    };
    let mut b = Table2Builder::new(MemSink::default(), o, ilv_page_util::ID).expect("new");
    b.range_dels(Arc::new(l.finish())).expect("range_dels");
    b.finish().expect("an entry-free table").0.pages
}

/// §I.4.1 step 8: a table of range tombstones only, built under
/// `Interleaved`, has no `ILV_TABLE`, `ilv_map_pages` 0 and the bytes of
/// the one built under `Runs`.
#[test]
fn entry_free_table_is_the_runs_table() {
    let runs = tombstones_only(ValueLayout::Runs);
    for mb in [1u8, 4, 16] {
        let ilv = tombstones_only(ValueLayout::Interleaved { max_back: mb });
        let (flags, map) = ilv_util::footer_ilv(&ilv);
        assert_eq!(
            (flags & 2, map),
            (0, 0),
            "max_back {mb}: an entry-free footer has no ILV_TABLE and no map pages"
        );
        assert!(
            ilv == runs,
            "max_back {mb}: the bytes differ from the Runs table's"
        );
    }
}

// ───────────────────────────── options ─────────────────────────────

fn cfg(layout: ValueLayout) -> BuilderConfig {
    BuilderConfig {
        value_layout: layout,
        ..BuilderConfig::default()
    }
}

/// §I.6: `max_back` 1..=16 (the format bound `ILV_BACK_MAX`); outside it
/// the builder refuses with `InvalidArgument`; the default is `Runs`.
#[test]
fn builder_config_checks_max_back() {
    assert_eq!(ILV_BACK_MAX, 16);
    assert_eq!(BuilderConfig::default().value_layout, ValueLayout::Runs);
    assert_eq!(ValueLayout::default(), ValueLayout::Runs);
    for mb in [0u8, 17, 255] {
        let c = cfg(ValueLayout::Interleaved { max_back: mb });
        assert!(
            matches!(c.validate(), Err(Error::InvalidArgument(_))),
            "max_back {mb}: validate"
        );
        assert!(
            matches!(
                GroupBuilder::new(c, ilv_page_util::ID),
                Err(Error::InvalidArgument(_))
            ),
            "max_back {mb}: GroupBuilder::new"
        );
    }
    for mb in [1u8, 4, 16] {
        let c = cfg(ValueLayout::Interleaved { max_back: mb });
        c.validate()
            .unwrap_or_else(|e| panic!("max_back {mb}: validate: {e}"));
    }
}

/// §I.6: `Options::value_layout` defaults to `Runs` (until FLIP1); a
/// `max_back` outside 1..=16 is `InvalidArgument` at open, naming the
/// field; nothing is clamped.
#[test]
fn options_value_layout_is_checked_at_open() {
    assert_eq!(Options::default().value_layout, ValueLayout::Runs);
    for mb in [0u8, 17] {
        let mut o = Options::legacy_runs();
        o.value_layout = ValueLayout::Interleaved { max_back: mb };
        match Db::open(Arc::new(SimFs::new()), Path::new("/db"), o) {
            Err(Error::InvalidArgument(m)) => assert!(
                m.contains("max_back") || m.contains("value_layout"),
                "max_back {mb}: the error names the field: {m}"
            ),
            Err(e) => panic!("max_back {mb}: want InvalidArgument, got {e:?}"),
            Ok(_) => panic!("max_back {mb}: the open must refuse"),
        }
    }
    for mb in [1u8, 16] {
        let mut o = Options::legacy_runs();
        o.value_layout = ValueLayout::Interleaved { max_back: mb };
        let db = Db::open(Arc::new(SimFs::new()), Path::new("/db"), o)
            .unwrap_or_else(|e| panic!("max_back {mb}: open: {e}"));
        db.close().unwrap();
    }
}
