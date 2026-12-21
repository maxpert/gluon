//! Slice CC (implementer's tests): the clean-store, read-path and repair
//! checks of `tests/cc_verify.rs` and `tests/cc_repair.rs` on the packed
//! store's dictionary specs that those tests never reach.
//!
//! Every spec list of those tests that holds a no-dictionary spec stops at
//! it: `cc_util::check_fixture` asks for 3 kind 2 entries, and without a
//! dictionary the fixture's 1,500-3,000 B text values pack to 645-1,170 B
//! (all above `C` = 512, so all kind 5; measured with the fixture's own
//! generator). The specs after it (`L0 ilv4 dict`, `L1 runs dict`) are run
//! here, with the same assertions.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test cc_impl_dict_specs`.

mod audit_util;
mod bg_util;
mod cc_util;
mod repair_util;
mod verify_util;

use gluon_storage::Error;
use gluon_storage::db::ValueLayout;
use gluon_storage::fs::SimFs;
use gluon_storage::repair::{RepairOptions, RepairReport, repair};

use cc_util::*;

/// The dictionary specs the frozen loops do not reach.
fn dict_specs() -> Vec<Spec> {
    vec![
        Spec::new(Shape::L0, ValueLayout::Runs, true),
        Spec::new(Shape::L0, ilv4(), true),
        Spec::new(Shape::L1, ValueLayout::Runs, true),
        Spec::new(Shape::L1, ilv4(), true),
    ]
}

fn run_repair(fx: &Fixture, fs: &SimFs, rebuild: bool, what: &str) -> RepairReport {
    let mut ro = RepairOptions::new(fx.opts.clone());
    ro.rebuild_manifest = rebuild;
    no_panic(|| repair(verify_util::arc(fs), verify_util::dir(), &ro))
        .unwrap_or_else(|p| panic!("{what}: repair panicked: {p}"))
        .unwrap_or_else(|e| panic!("{what}: repair returned Err: {e:?}"))
}

fn check_repaired(fx: &Fixture, fs: &SimFs, want: &Model, what: &str) {
    let db = verify_util::open(fs, fx.opts.clone())
        .unwrap_or_else(|e| panic!("{what}: open the repaired store: {e}"));
    for (k, v) in want {
        check_get(&db, k, v.as_ref(), false, what);
    }
    let r = db
        .verify()
        .unwrap_or_else(|e| panic!("{what}: verify: {e}"));
    assert!(r.is_clean(), "{what}: {}", verify_util::show(&r));
    db.close().expect("close");
}

#[test]
fn clean_dict_stores_verify_clean_decoding_every_packed_value() {
    for spec in dict_specs() {
        let fx = packed_store(&spec);
        let what = fx.what();
        let db = fx.open_ok();
        let r = db
            .verify()
            .unwrap_or_else(|e| panic!("{what}: verify: {e}"));
        db.close().expect("close");
        assert!(r.is_clean(), "{what}: {}", verify_util::show(&r));
        let t = r
            .table_reports
            .iter()
            .find(|t| t.file.ends_with(&fx.table.name))
            .expect("the packed table's report");
        assert_eq!(
            t.packed_values,
            fx.packed().len() as u64,
            "{what}: packed_values"
        );
    }
}

#[test]
fn dict_stores_never_read_stored_bytes() {
    for spec in dict_specs() {
        let fx = packed_store(&spec);
        let what = fx.what();
        let db = fx.open_ok();
        for k in fx.raw_keys().iter().chain(&fx.tomb_keys()) {
            check_get(&db, k, fx.model[k].as_ref(), false, &what);
        }
        for k in fx.packed_keys() {
            check_get(&db, &k, fx.model[&k].as_ref(), true, &what);
        }
        match db.scan(b"", None, usize::MAX) {
            Ok(got) => {
                let want: Vec<(Vec<u8>, Vec<u8>)> = fx
                    .model
                    .iter()
                    .filter_map(|(k, v)| v.clone().map(|v| (k.clone(), v)))
                    .collect();
                assert!(got == want, "{what}: a scan answered wrong values");
            }
            Err(Error::Corruption(_)) => {}
            Err(e) => panic!("{what}: scan: {e}"),
        }
        let r = db.compact_all();
        let what = format!("{what}: after compact_all ({r:?})");
        for (k, v) in &fx.model {
            check_get(&db, k, v.as_ref(), true, &what);
        }
        db.close().expect("close");
    }
}

#[test]
fn dict_stores_repair_whole() {
    for spec in dict_specs() {
        for rebuild in [false, true] {
            let fx = packed_store(&spec);
            let what = format!("{}, rebuild_manifest {rebuild}", fx.what());
            let r = run_repair(&fx, &fx.fs, rebuild, &what);
            let tr = r
                .tables
                .iter()
                .find(|t| t.number == fx.table.meta.number)
                .unwrap_or_else(|| panic!("{what}: no table report"));
            assert_eq!(
                (tr.entries_recovered, tr.values_lost, tr.lost_ranges.len()),
                (KEYS, 0, 0),
                "{what}: {tr:?}"
            );
            check_repaired(&fx, &fx.fs, &fx.model, &what);
        }
    }
}

#[test]
fn undecodable_dict_value_is_lost_alone_on_ilv() {
    let spec = Spec::new(Shape::L1, ilv4(), true);
    let base = packed_store(&spec);
    for i in [base.first_kind2(), base.first_kind5()] {
        let fx = packed_store(&spec.clone().plant(i, Plant::LenPlusOne));
        let bad = fx.nth_packed(i).key.clone();
        let what = format!("{}: entry {i}", fx.what());
        let r = run_repair(&fx, &fx.fs, false, &what);
        let tr = r
            .tables
            .iter()
            .find(|t| t.number == fx.table.meta.number)
            .unwrap_or_else(|| panic!("{what}: no table report"));
        assert_eq!(tr.entries_recovered, KEYS - 1, "{what}: {tr:?}");
        assert_eq!(tr.values_lost, 1, "{what}: {tr:?}");
        assert!(
            tr.lost_ranges.iter().any(|lr| lr.contains(&bad)),
            "{what}: {tr:?}"
        );
        let mut want = fx.model.clone();
        want.insert(bad, None);
        check_repaired(&fx, &fx.fs, &want, &what);
    }
}

/// `RUSTFLAGS='--cfg gluon_canary'`: the two canaries whose frozen tests
/// stop at the no-dictionary fixture fail these instead (and these pass
/// with nothing planted).
#[cfg(gluon_canary)]
mod canaries {
    use gluon_storage::page::canary as pc;
    use gluon_storage::verify::canary as vc;

    #[test]
    fn skips_packed_decode_fails_the_clean_dict_verify() {
        vc::plant(None);
        super::no_panic(super::clean_dict_stores_verify_clean_decoding_every_packed_value)
            .unwrap_or_else(|e| panic!("must pass unplanted: {e}"));
        vc::plant(Some(vc::Canary::CcSkipsPackedDecode));
        let got =
            super::no_panic(super::clean_dict_stores_verify_clean_decoding_every_packed_value);
        vc::plant(None);
        assert!(got.is_err(), "CcSkipsPackedDecode passed");
    }

    #[test]
    fn lends_stored_fails_the_dict_repair() {
        pc::plant(None);
        super::no_panic(super::dict_stores_repair_whole)
            .unwrap_or_else(|e| panic!("must pass unplanted: {e}"));
        pc::plant(Some(pc::Canary::CcRepairLendsStored));
        let got = super::no_panic(super::dict_stores_repair_whole);
        pc::plant(None);
        assert!(got.is_err(), "CcRepairLendsStored passed");
    }
}
