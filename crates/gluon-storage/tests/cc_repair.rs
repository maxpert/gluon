//! Slice CC, C6 (design 06 §3.3 "one corrupt dictionary page", repair row;
//! §I.5.3; CB review minor 4): repair on codec-1 tables. Repair parsed
//! every key page under `CodecContext::NONE` until now, so a codec-1 key
//! page was junk and its entries were lost. The fixture is
//! `tests/cc_util`'s packed store (read its module docs).
//!
//! - **Clean:** a packed store repairs whole (through the manifest and
//!   with `rebuild_manifest`): every raw entry, tombstone and packed entry
//!   salvaged, the packed ones decoded (the repaired store reads every
//!   value, written raw under the current options), and it verifies
//!   clean. Runs and ILV, with a dictionary and without.
//! - **A corrupt dictionary page:** the raw entries and tombstones are
//!   salvaged; every packed entry under the failed slot is reported lost,
//!   with a key range that holds it, and reads as absent.
//! - **A packed value that does not decode (F7):** that entry alone is
//!   lost; every other entry is salvaged.
//! - **A lost footer** (§3.3: the directory is lost with it): the raw
//!   entries are salvaged; the packed entries are reported lost with
//!   their key ranges.
//! - **Crash:** repair of a packed store cut after a seeded number of
//!   operations, `PowerLoss` or `Process`, up to 3 cycles per seed (until a cycle leaves it repaired): the
//!   store opens as the old one or a repaired one, never anything else; no
//!   original is gone; every key reads the model (slice CD: the old store's
//!   packed keys too, since C8; no `Corruption` accepted); a final
//!   repair without a crash gives the reference report and a store that
//!   reads the model.
//!
//! **Slice CD (CC review minors 1 and 4, item 7):**
//!
//! - a lost footer on a table with a dictionary and no large region: the
//!   dictionary region is not read as group pages: no spurious lost range
//!   (runs: `[largest, largest]`), no dictionary page in
//!   `unreferenced_value_bytes` (ILV);
//! - a lost footer with a dictionary on ILV and at L0 (raw key pages,
//!   codec 0, beside slot-1 packed ones): the raw entries salvaged, the
//!   packed ones lost with their ranges;
//! - L1 + ILV + dictionary repairs whole;
//! - the codec cursor's budget term: L0 tables with a dictionary of `L` B
//!   each, as many as make `n × (window + decoder context + 65,536 + L)`
//!   fit the background share by less than `n` bytes: repair is
//!   `OverBudget` before any write (the dictionary read buffer, minor 4, is
//!   charged too); the same tables raw repair.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 6; Small is at most 20),
//! `GLUON_CRASH_SEED=n` replays one. Every failure names its seed.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test cc_repair`.

mod audit_util;
mod bg_util;
mod cc_util;
mod cd_util;
mod repair_util;
mod verify_util;

use std::collections::{BTreeMap, BTreeSet};

use gluon_storage::db::ValueLayout;
use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::repair::{RepairOptions, RepairReport, TableRepair, repair};

use cc_util::*;

fn run_repair(fx: &Fixture, fs: &SimFs, rebuild: bool, what: &str) -> RepairReport {
    let mut ro = RepairOptions::new(fx.opts.clone());
    ro.rebuild_manifest = rebuild;
    no_panic(|| repair(verify_util::arc(fs), verify_util::dir(), &ro))
        .unwrap_or_else(|p| panic!("{what}: repair panicked: {p}"))
        .unwrap_or_else(|e| panic!("{what}: repair returned Err: {e:?}"))
}

fn table<'a>(r: &'a RepairReport, number: u64, what: &str) -> &'a TableRepair {
    r.tables
        .iter()
        .find(|t| t.number == number)
        .unwrap_or_else(|| panic!("{what}: table {number} is not in the report: {r:?}"))
}

/// The repaired store reads `want` (every key of the fixture) exactly,
/// and verifies clean.
#[track_caller]
fn check_repaired(fx: &Fixture, fs: &SimFs, want: &Model, what: &str) {
    let db = verify_util::open(fs, fx.opts.clone())
        .unwrap_or_else(|e| panic!("{what}: open the repaired store: {e}"));
    for (k, v) in want {
        check_get(&db, k, v.as_ref(), false, what);
    }
    let r = no_panic(|| db.verify())
        .unwrap_or_else(|p| panic!("{what}: verify panicked: {p}"))
        .unwrap_or_else(|e| panic!("{what}: verify: {e}"));
    assert!(
        r.is_clean(),
        "{what}: the repaired store: {}",
        verify_util::show(&r)
    );
    db.close().expect("close");
}

#[track_caller]
fn in_a_lost_range(tr: &TableRepair, k: &[u8], what: &str) {
    assert!(
        tr.lost_ranges.iter().any(|r| r.contains(k)),
        "{what}: packed key {} is in no lost range: {:?}",
        show(k),
        tr.lost_ranges
    );
}

// ───────────────────────────── clean ─────────────────────────────

/// CB minor 4, §3.3: a codec-1 table repairs whole; its packed values are
/// decoded and salvaged.
#[test]
fn clean_packed_store_repairs_whole() {
    for spec in clean_specs() {
        for rebuild in [false, true] {
            let fx = packed_store(&spec);
            let what = format!("{}, rebuild_manifest {rebuild}", fx.what());
            let r = run_repair(&fx, &fx.fs, rebuild, &what);
            let tr = table(&r, fx.table.meta.number, &what);
            assert_eq!(
                (tr.entries_recovered, tr.values_lost, tr.lost_ranges.len()),
                (KEYS, 0, 0),
                "{what}: (entries_recovered, values_lost, lost ranges): {tr:?}"
            );
            assert!(!r.lost(), "{what}: lost(): {r:?}");
            check_repaired(&fx, &fx.fs, &fx.model, &what);
        }
    }
}

// ───────────────────────────── a corrupt dictionary ─────────────────────────────

/// §3.3's repair row: raw entries salvaged; every packed entry under the
/// failed slot lost with its key range, never salvaged with a wrong value.
#[test]
fn corrupt_dictionary_loses_the_packed_entries_only() {
    let fx = packed_store(&Spec::new(Shape::L1, ValueLayout::Runs, true));
    edit_byte(&fx, dict_page(&fx), 100, |b| b ^ 0x20);
    let what = format!("{}: dictionary page damaged", fx.what());
    let r = run_repair(&fx, &fx.fs, false, &what);
    let tr = table(&r, fx.table.meta.number, &what);
    let packed = fx.packed_keys();
    assert_eq!(
        tr.entries_recovered,
        KEYS - packed.len() as u64,
        "{what}: entries_recovered (the raw ones): {tr:?}"
    );
    for k in &packed {
        in_a_lost_range(tr, k, &what);
    }
    assert!(r.lost(), "{what}: lost() is false");
    let mut want = fx.model.clone();
    for k in &packed {
        want.insert(k.clone(), None);
    }
    check_repaired(&fx, &fx.fs, &want, &what);
}

// ───────────────────────────── one bad value ─────────────────────────────

/// A packed value that fails its decode (F7) is lost; nothing else is.
#[test]
fn undecodable_packed_value_is_lost_alone() {
    for spec in [
        Spec::new(Shape::L1, ValueLayout::Runs, true),
        Spec::new(Shape::L1, ilv4(), false),
    ] {
        let base = packed_store(&spec);
        for i in [base.first_kind2(), base.first_kind5()] {
            let fx = packed_store(&spec.clone().plant(i, Plant::LenPlusOne));
            let bad = fx.nth_packed(i).key.clone();
            let what = format!("{}: entry {i} ({})", fx.what(), show(&bad));
            let r = run_repair(&fx, &fx.fs, false, &what);
            let tr = table(&r, fx.table.meta.number, &what);
            assert_eq!(
                tr.entries_recovered,
                KEYS - 1,
                "{what}: entries_recovered: {tr:?}"
            );
            assert!(
                tr.values_lost == 1 || tr.lost_ranges.iter().any(|lr| lr.contains(&bad)),
                "{what}: the bad entry is reported lost: {tr:?}"
            );
            assert!(r.lost(), "{what}: lost() is false");
            let mut want = fx.model.clone();
            want.insert(bad, None);
            check_repaired(&fx, &fx.fs, &want, &what);
        }
    }
}

// ───────────────────────────── a lost footer ─────────────────────────────

/// §3.3: "A lost footer also loses the directory, so packed entries are
/// then lost too": the raw entries are salvaged by the page walk, the
/// packed ones reported lost with their key ranges.
#[test]
fn lost_footer_salvages_the_raw_entries() {
    let fx = packed_store(&Spec::new(Shape::L1, ValueLayout::Runs, true));
    edit_byte(&fx, fx.table.pages() - 1, 0x200, |b| b ^ 0x01);
    let what = format!("{}: footer damaged", fx.what());
    let r = run_repair(&fx, &fx.fs, false, &what);
    let tr = table(&r, fx.table.meta.number, &what);
    let packed = fx.packed_keys();
    assert_eq!(
        tr.entries_recovered,
        KEYS - packed.len() as u64,
        "{what}: entries_recovered (every raw entry): {tr:?}"
    );
    for k in &packed {
        in_a_lost_range(tr, k, &what);
    }
    let mut want = fx.model.clone();
    for k in &packed {
        want.insert(k.clone(), None);
    }
    check_repaired(&fx, &fx.fs, &want, &what);
}

/// CC review major 1 (ruling): with no footer, a slot-0 packed value is
/// still salvaged. It needs no dictionary directory: its bytes are covered
/// by the key-page checksum (kind 2) or by `rhash` (kind 5), and it decodes
/// with no dictionary. Only values in slots >= 1 go with the footer (§3.3;
/// `lost_footer_salvages_the_raw_entries` above). The footer of a
/// no-dictionary packed store is damaged: repair recovers every entry, loses
/// no value and no range, and the repaired store reads the model (kinds 2
/// and 5 included) and verifies clean. Runs and ILV, `L0` and `L1`; every
/// spec runs, and the failures are reported together.
#[test]
fn lost_footer_salvages_slot0_packed_values() {
    let mut failures = Vec::new();
    for spec in [
        Spec::new(Shape::L1, ValueLayout::Runs, false),
        Spec::new(Shape::L1, ilv4(), false),
        Spec::new(Shape::L0, ValueLayout::Runs, false),
        Spec::new(Shape::L0, ilv4(), false),
    ] {
        let name = spec.name();
        let run = no_panic(|| {
            let fx = packed_store(&spec);
            let what = format!("{}: footer damaged", fx.what());
            assert!(
                fx.dict.is_none(),
                "{what}: test bug: the fixture has a dictionary"
            );
            let packed = fx.packed();
            assert!(
                packed.iter().any(|e| e.is_kind2()) && packed.iter().any(|e| e.is_kind5()),
                "{what}: test bug: the fixture lacks packed kind 2 or kind 5 entries"
            );
            edit_byte(&fx, fx.table.pages() - 1, 0x200, |b| b ^ 0x01);
            let r = run_repair(&fx, &fx.fs, false, &what);
            let tr = table(&r, fx.table.meta.number, &what);
            assert_eq!(
                (tr.entries_recovered, tr.values_lost, tr.lost_ranges.len()),
                (KEYS, 0, 0),
                "{what}: (entries_recovered, values_lost, lost ranges) with {} packed \
                 slot-0 entries: {tr:?}",
                packed.len()
            );
            check_repaired(&fx, &fx.fs, &fx.model, &what);
        });
        if let Err(p) = run {
            failures.push(format!("{name}: {p}"));
        }
    }
    assert!(
        failures.is_empty(),
        "{} of 4 specs failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

// ───────────────────────────── slice CD: lost footers ─────────────────────────────

/// The checks of a footer-lost repair of `fx` (a dictionary table): every
/// raw entry and tombstone salvaged, every packed one lost and in a lost
/// range, every lost range holding a packed key, no unreferenced value
/// bytes (no value page is lost), and the repaired store reads the model
/// less the packed keys (absent: a lost range never lets an older version
/// through).
fn lost_footer_loses_slot1_only(fx: &Fixture, what: &str) {
    edit_byte(fx, fx.table.pages() - 1, 0x200, |b| b ^ 0x01);
    let r = run_repair(fx, &fx.fs, false, what);
    let tr = table(&r, fx.table.meta.number, what);
    let packed = fx.packed_keys();
    assert_eq!(
        tr.entries_recovered,
        KEYS - packed.len() as u64,
        "{what}: entries_recovered (every raw entry and tombstone): {tr:?}"
    );
    for k in &packed {
        in_a_lost_range(tr, k, what);
    }
    for lr in &tr.lost_ranges {
        assert!(
            packed.iter().any(|k| lr.contains(k)),
            "{what}: a lost range with no packed key in it: {lr:?} (all: {:?})",
            tr.lost_ranges
        );
    }
    assert_eq!(
        tr.unreferenced_value_bytes, 0,
        "{what}: unreferenced_value_bytes (every value page is covered by a surviving key page)"
    );
    let mut want = fx.model.clone();
    for k in &packed {
        want.insert(k.clone(), None);
    }
    check_repaired(fx, &fx.fs, &want, what);
}

/// CC review minor 1 (`group_end_by_walk`): with no footer, the walk must
/// not read the dictionary region as group pages. A table with a
/// dictionary and no large region (key 7's large value replaced, so
/// nothing masks it), its largest key raw: the footer damaged. Runs: no
/// spurious lost range (`[largest, largest]`); ILV: the dictionary pages
/// are not counted in `unreferenced_value_bytes`.
#[test]
fn lost_footer_does_not_walk_the_dictionary_region() {
    for layout in [ValueLayout::Runs, ilv4()] {
        let spec = Spec::new(Shape::L1, layout, true)
            .with_value(LARGE_AT, b"no large value here".to_vec(), None)
            .with_value(KEYS - 1, text(&mut SimRng::new(0xCD_0001), 60), None);
        let fx = packed_store(&spec);
        let what = format!("{}: footer damaged", fx.what());
        assert!(
            fx.table.large_pages().is_empty(),
            "{what}: fixture: no large region"
        );
        assert!(
            fx.table.footer.codec.dict_pages > 0,
            "{what}: fixture: a dictionary region"
        );
        assert!(
            !fx.packed_keys().contains(&key(KEYS - 1)),
            "{what}: fixture: the largest key is raw"
        );
        lost_footer_loses_slot1_only(&fx, &what);
    }
}

/// Item 7 (no test covered a footer-less table that mixes slot 0, its raw
/// key pages, and slot 1, its packed ones, beyond L1 runs): ILV at L1, and
/// runs and ILV at L0 (tombstones, and an L1 underlay).
#[test]
fn lost_footer_with_a_dictionary_on_ilv_and_l0() {
    for spec in [
        Spec::new(Shape::L1, ilv4(), true),
        Spec::new(Shape::L0, ValueLayout::Runs, true),
        Spec::new(Shape::L0, ilv4(), true),
    ] {
        let fx = packed_store(&spec);
        let what = format!("{}: footer damaged", fx.what());
        lost_footer_loses_slot1_only(&fx, &what);
    }
}

/// Item 7 (`cc_impl_dict_specs` was deleted): L1 + ILV + dictionary
/// repairs whole, through the manifest and with `rebuild_manifest`.
#[test]
fn l1_ilv_dictionary_store_repairs_whole() {
    for rebuild in [false, true] {
        let fx = packed_store(&Spec::new(Shape::L1, ilv4(), true));
        let what = format!("{}, rebuild_manifest {rebuild}", fx.what());
        let r = run_repair(&fx, &fx.fs, rebuild, &what);
        let tr = table(&r, fx.table.meta.number, &what);
        assert_eq!(
            (tr.entries_recovered, tr.values_lost, tr.lost_ranges.len()),
            (KEYS, 0, 0),
            "{what}: (entries_recovered, values_lost, lost ranges): {tr:?}"
        );
        check_repaired(&fx, &fx.fs, &fx.model, &what);
    }
}

// ───────────────────────────── slice CD: the codec budget term ─────────────────────────────

/// A runs cursor's window (§I.5.3, `repair.rs` `window_pages`): one group
/// at least (1 + the table's run pages, at most 64), 16 pages at least,
/// no more than the group region, in bytes.
fn runs_window(f: &gluon_storage::table2::Footer) -> u64 {
    let runs = f.group_pages - f.key_pages;
    let group = 1 + runs.min(64);
    u64::from(group.max(16).min(f.group_pages.max(group))) * 4096
}

/// `n` L0 runs tables of the same 16 keys' shape (keys interleaved, so
/// each is its own cursor), each with a dictionary of `l` bytes (or raw).
fn budget_store(n: u64, l: usize, twin: Twin) -> cd_util::Multi {
    let tables: Vec<cd_util::TableSpec> = (0..n)
        .map(|t| {
            let ents = (0..16u64)
                .map(|j| (key(j * n + t), value(10 + j)))
                .collect();
            (ents, Some(cd_util::dict_of(l, 0xB0 + t)))
        })
        .collect();
    cd_util::several_tables(
        ValueLayout::Runs,
        &tables,
        twin,
        &format!("{n} L0 tables, dictionaries of {l} B"),
    )
}

/// CC review minor 4 and item 7 (`cursor_bytes` with `codec_mask != 0`
/// was untested): each codec cursor needs its window, one decoder context
/// and one 65,536 B decoded value, its dictionaries, and (minor 4) the
/// buffer it reads them into. With `n` tables whose sum without that
/// buffer fits the background share by less than `n` bytes, repair is
/// `OverBudget` and changes nothing; the same tables raw repair.
#[test]
fn codec_cursors_are_charged_with_their_decoder_and_dictionary_buffer() {
    use gluon_storage::budget::background_reserve;
    use gluon_storage::compress::{DECODER_CONTEXT_BYTES, MAX_RAW_LEN};
    let d = (DECODER_CONTEXT_BYTES + MAX_RAW_LEN) as u64;
    let o = opts(ValueLayout::Runs);
    let share = background_reserve(&o);
    // The window depends a little on the dictionary (stored lengths): fix
    // the point in a few rounds.
    let mut w = runs_window(&budget_store(1, 30_000, Twin::Packed).tables[0].footer);
    let mut found = None;
    for _ in 0..4 {
        let n = share.div_ceil(w + d + 60_000);
        let l = (share / n).saturating_sub(w + d);
        assert!(
            (1_024..=65_535).contains(&l),
            "test bug: share {share} B, window {w} B: dictionary {l} B over {n} tables"
        );
        let m = budget_store(n, l as usize, Twin::Packed);
        let ws: Vec<u64> = m.tables.iter().map(|t| runs_window(&t.footer)).collect();
        let dicts: u64 = m
            .tables
            .iter()
            .flat_map(|t| t.footer.codec.dicts.iter().map(|x| u64::from(x.len)))
            .sum();
        let sum = ws.iter().sum::<u64>() + n * d + dicts;
        if sum <= share && share - sum < n {
            found = Some((m, n, l, sum));
            break;
        }
        w = ws[0];
    }
    let (m, n, l, sum) = found.unwrap_or_else(|| {
        panic!("test bug: no table count and dictionary length tie the share {share} B")
    });
    let what = format!(
        "{}: share {share} B, without the dictionary buffer {sum} B",
        m.what
    );
    let before = verify_util::image(&m.fs, verify_util::dir());
    match no_panic(|| {
        repair(
            verify_util::arc(&m.fs),
            verify_util::dir(),
            &RepairOptions::new(o.clone()),
        )
    }) {
        Err(p) => panic!("{what}: repair panicked: {p}"),
        Ok(Err(gluon_storage::Error::OverBudget(_))) => {}
        Ok(other) => panic!("{what}: want OverBudget, got {:?}", other.map(|r| r.lost())),
    }
    assert!(
        verify_util::image(&m.fs, verify_util::dir()) == before,
        "{what}: a repair refused OverBudget changed the store"
    );
    let raw = budget_store(n, l as usize, Twin::Raw);
    let r = no_panic(|| {
        repair(
            verify_util::arc(&raw.fs),
            verify_util::dir(),
            &RepairOptions::new(o.clone()),
        )
    })
    .unwrap_or_else(|p| panic!("{what} (raw): repair panicked: {p}"))
    .unwrap_or_else(|e| panic!("{what}: the same tables raw must repair: {e:?}"));
    assert!(!r.lost(), "{what} (raw): lost: {r:?}");
}

// ───────────────────────────── crash ─────────────────────────────

const DEFAULT_SEEDS: u64 = 6;
const CYCLES: u32 = 3;

fn crash_seeds() -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_CRASH_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_CRASH_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(DEFAULT_SEEDS);
    (0..n).collect()
}

/// The table numbers of the version `fs` recovers, and its non-empty
/// levels.
fn version(fs: &SimFs, what: &str) -> (BTreeSet<u64>, Vec<usize>) {
    let st = gluon_storage::manifest::recover(&verify_util::arc(fs), verify_util::dir())
        .unwrap_or_else(|e| panic!("{what}: the manifest does not recover: {e}"));
    let numbers = st.levels.iter().flatten().map(|m| m.number).collect();
    let levels = st
        .levels
        .iter()
        .enumerate()
        .filter(|(_, l)| !l.is_empty())
        .map(|(i, _)| i)
        .collect();
    (numbers, levels)
}

#[derive(Debug, PartialEq, Eq)]
enum After {
    Old,
    Repaired,
}

/// After a crash: the store opens, as the old store or a repaired one; no
/// original is gone; reads as the module docs say.
fn check_crashed(
    fx: &Fixture,
    fs: &SimFs,
    originals: &BTreeMap<u64, Vec<u8>>,
    what: &str,
) -> After {
    let (numbers, levels) = version(fs, what);
    let orig: BTreeSet<u64> = originals.keys().copied().collect();
    let max_orig = orig.iter().copied().max().unwrap_or(0);
    let after = if numbers == orig {
        After::Old
    } else if levels.len() == 1 && levels[0] >= 1 && numbers.iter().all(|&n| n > max_orig) {
        After::Repaired
    } else {
        panic!("{what}: neither the old store nor a repaired one: {numbers:?} in levels {levels:?}")
    };
    repair_util::assert_originals_kept(&*verify_util::arc(fs), originals, what);
    let db = verify_util::open(fs, fx.opts.clone())
        .unwrap_or_else(|e| panic!("{what}: open after the crash ({after:?}): {e}"));
    let packed: BTreeSet<Vec<u8>> = fx.packed_keys().into_iter().collect();
    for (k, v) in &fx.model {
        if !packed.contains(k) {
            check_get(&db, k, v.as_ref(), false, what);
        }
    }
    for k in &packed {
        check_get(
            &db,
            k,
            fx.model[k].as_ref(),
            false,
            &format!("{what} ({after:?})"),
        );
    }
    db.close().expect("close");
    after
}

/// The counts of a report that a crash-free rerun must reproduce.
fn counts(r: &RepairReport) -> Vec<(u64, u64, u64, usize)> {
    r.tables
        .iter()
        .map(|t| {
            (
                t.number,
                t.entries_recovered,
                t.values_lost,
                t.lost_ranges.len(),
            )
        })
        .collect()
}

#[test]
fn repair_crash_cycles_on_a_packed_store() {
    let fx = packed_store(&Spec::new(Shape::L0, ValueLayout::Runs, true));
    let originals: BTreeMap<u64, Vec<u8>> =
        repair_util::table_bytes(&verify_util::sim_tables(&fx.fs));
    // The reference: a repair of a copy, no crash.
    let twin = fx.fs.fork();
    let before = twin.mutating_ops();
    let reference = run_repair(&fx, &twin, false, "reference");
    let ops = twin.mutating_ops() - before;
    assert!(
        ops > 4,
        "fixture: the reference repair made {ops} operations"
    );
    let tr = table(&reference, fx.table.meta.number, "reference");
    assert_eq!(
        (tr.entries_recovered, tr.values_lost, tr.lost_ranges.len()),
        (KEYS, 0, 0),
        "reference: the packed table salvaged whole: {tr:?}"
    );
    let mut failed = Vec::new();
    for seed in crash_seeds() {
        let res = no_panic(|| {
            let mut rng = SimRng::new(seed ^ 0xCC_C4A5);
            let mut fs = fx.fs.fork();
            let mut hist = Vec::new();
            for cycle in 0..CYCLES {
                let cut = 1 + rng.below(ops);
                let kind = if rng.chance(1, 2) {
                    CrashKind::PowerLoss
                } else {
                    CrashKind::Process
                };
                fs.cut_power_after(cut);
                let r = no_panic(|| {
                    repair(
                        verify_util::arc(&fs),
                        verify_util::dir(),
                        &RepairOptions::new(fx.opts.clone()),
                    )
                })
                .unwrap_or_else(|p| panic!("seed {seed} cycle {cycle}: repair panicked: {p}"));
                let _ = fs.take_cut();
                hist.push(format!("cut {cut} {kind:?} ({})", r.is_ok()));
                fs = fs.crash(kind, &mut rng);
                let what = format!("seed {seed} cycle {cycle} {hist:?}");
                if check_crashed(&fx, &fs, &originals, &what) == After::Repaired {
                    break;
                }
            }
            let what = format!("seed {seed} final {hist:?}");
            let (numbers, _) = version(&fs, &what);
            if numbers.iter().copied().eq(originals.keys().copied()) {
                let r = run_repair(&fx, &fs, false, &what);
                assert_eq!(counts(&r), counts(&reference), "{what}: the rerun's counts");
            }
            assert_eq!(
                check_crashed(&fx, &fs, &originals, &what),
                After::Repaired,
                "{what}"
            );
            check_repaired(&fx, &fs, &fx.model, &what);
        });
        if let Err(p) = res {
            eprintln!("seed {seed} FAILED: {p}");
            failed.push(seed);
        }
    }
    assert!(
        failed.is_empty(),
        "failing seeds {failed:?} (replay one with GLUON_CRASH_SEED=n)"
    );
}

// ───────────────────────────── canaries ─────────────────────────────

/// `RUSTFLAGS='--cfg gluon_canary'`: each planted bug fails its named
/// test; with nothing planted the test passes.
#[cfg(gluon_canary)]
mod canaries {
    use gluon_storage::page::canary as pc;

    #[track_caller]
    fn page_canary(c: pc::Canary, name: &str, f: fn()) {
        pc::plant(None);
        if let Err(e) = super::no_panic(f) {
            panic!("{name}: must pass with nothing planted, failed: {e}");
        }
        pc::plant(Some(c));
        let got = super::no_panic(f);
        pc::plant(None);
        assert!(
            got.is_err(),
            "canary {c:?}: must fail {name}, but it passed"
        );
    }

    #[test]
    fn lends_stored_bytes() {
        page_canary(
            pc::Canary::CcRepairLendsStored,
            "clean_packed_store_repairs_whole",
            super::clean_packed_store_repairs_whole,
        );
    }

    #[test]
    fn skips_dict_check() {
        page_canary(
            pc::Canary::CcRepairSkipsDictCheck,
            "corrupt_dictionary_loses_the_packed_entries_only",
            super::corrupt_dictionary_loses_the_packed_entries_only,
        );
    }
}
