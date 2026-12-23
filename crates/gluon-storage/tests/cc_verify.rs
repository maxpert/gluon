//! `Db::verify` and `gluon-fsck` decode every packed value, and the engine never serves a packed
//! value's stored bytes as its value. The fixture is `tests/cc_util`'s packed store (read its
//! module docs).
//!
//! **Verify** (each plant keeps every checksum valid; each problem names
//! its F-rule, its table and, where the rule has one, its key page and
//! dictionary slot):
//!
//! - a clean packed store verifies clean and its table report counts every
//!   packed value decoded (`packed_values`), under `Runs` and ILV, with a
//!   dictionary and without, at L0 and at L1;
//! - F7: a value whose varint says one byte more than its block decodes to
//!   (kind 2 and kind 5; slot 1, and slot 0 without a dictionary), and one
//!   whose block's first match points before the dictionary;
//! - F9: bytes that are no block: cut to 2 bytes, or an op count of 0;
//! - F6: a varint not greater than the stored length (key page resealed);
//! - F1 (`codec_mask` exactness): bit 4 set on a table with no codec-4 key
//!   page; F16 (`packed_raw_bytes` exactness): the sum off by one;
//! - F14: a byte of the dictionary region flipped, and a non-zero byte in
//!   its zero tail: the problem names slot 1 and the page;
//! - fsck prints `packed_values` and the F14 rule with its slot, in text and
//!   JSON.
//!
//! **Reads:** a read never returns a packed value's stored bytes; it returns the raw value,
//! exactly: `get`, `multi_get` and `scan` of every key read the model, and a `compact_all` over
//! packed inputs succeeds and every key reads the model, before and after a reopen.
//!
//! **Damaged pages:** a damaged value page under a packed value is its checksum problem alone (no
//! decode rule, no spurious F16 on an intact footer), runs and ILV; a damaged key page suppresses
//! F16 (the sum is unknown); a clean L1 + ILV + dictionary store verifies clean, decoding every
//! packed value.
//!
//! Run: `cargo test -p gluon-storage --release --test cc_verify`.

mod audit_util;
mod cc_util;
mod verify_util;

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use gluon_storage::Error;
use gluon_storage::db::ValueLayout;
use gluon_storage::fs::Fs;
use gluon_storage::verify::{Problem, ProblemKind, Rule, VerifyReport};

use cc_util::*;

const BIN: &str = env!("CARGO_BIN_EXE_gluon-fsck");

// ───────────────────────────── helpers ─────────────────────────────

fn verify(fx: &Fixture) -> VerifyReport {
    let db = fx.open_ok();
    let r = no_panic(|| db.verify())
        .unwrap_or_else(|p| panic!("{}: verify panicked: {p}", fx.what()))
        .unwrap_or_else(|e| panic!("{}: verify returned Err: {e}", fx.what()));
    db.close().expect("close");
    r
}

fn show(r: &VerifyReport) -> String {
    let mut s = verify_util::show(r);
    for p in &r.problems {
        s.push_str(&format!("\n  rule {:?}", p.rule));
    }
    s
}

/// The one problem of `r`: on the packed table, with `rule`.
#[track_caller]
fn one(r: &VerifyReport, fx: &Fixture, rule: Rule, what: &str) -> Problem {
    assert_eq!(
        (r.problems.len(), r.problems_total),
        (1, 1),
        "{what}: want exactly one {rule:?} problem; {}",
        show(r)
    );
    let p = r.problems[0].clone();
    assert!(
        p.file.ends_with(&fx.table.name),
        "{what}: the problem names {}, not {}; {}",
        p.file,
        fx.table.name,
        show(r)
    );
    let f = p
        .rule
        .as_ref()
        .unwrap_or_else(|| panic!("{what}: the problem names no rule; {}", show(r)));
    assert_eq!(f.rule, rule, "{what}: the rule; {}", show(r));
    p
}

fn packed_values(r: &VerifyReport, fx: &Fixture) -> u64 {
    r.table_reports
        .iter()
        .find(|t| t.file.ends_with(&fx.table.name))
        .unwrap_or_else(|| panic!("{}: no table report: {:?}", fx.what(), r.table_reports))
        .packed_values
}

fn dict_spec() -> Spec {
    Spec::new(Shape::L0, ValueLayout::Runs, true)
}

// ───────────────────────────── clean ─────────────────────────────

/// Every packed value is decoded; a clean store is clean, and the table report counts them.
#[test]
fn clean_packed_stores_verify_clean_decoding_every_packed_value() {
    for spec in clean_specs() {
        let fx = packed_store(&spec);
        let what = fx.what();
        let r = verify(&fx);
        assert!(r.is_clean(), "{what}: {}", show(&r));
        assert_eq!(
            packed_values(&r, &fx),
            fx.packed().len() as u64,
            "{what}: packed_values (every packed entry decoded)"
        );
        if let Some(o) = &fx.other {
            let t = r
                .table_reports
                .iter()
                .find(|t| t.file.ends_with(&o.name))
                .expect("the other table's report");
            assert_eq!(t.packed_values, 0, "{what}: the codec-0 table");
        }
    }
}

// ───────────────────────────── decode rules ─────────────────────────────

/// F7 on a kind 2 value (slot 1): its key page and slot named.
#[test]
fn f7_kind2_value_that_decodes_short() {
    let base = packed_store(&dict_spec());
    let i = base.first_kind2();
    let fx = packed_store(&dict_spec().plant(i, Plant::LenPlusOne));
    let what = format!("{}: entry {i}", fx.what());
    let r = verify(&fx);
    let p = one(&r, &fx, Rule::F7, &what);
    let f = p.rule.unwrap();
    assert_eq!(
        f.key_page,
        Some(fx.key_page_of_kind2(i)),
        "{what}: key page; {}",
        show(&r)
    );
    assert_eq!(f.slot, Some(1), "{what}: slot; {}", show(&r));
    assert_eq!(
        packed_values(&r, &fx),
        fx.packed().len() as u64 - 1,
        "{what}: packed_values counts the values that decoded"
    );
}

/// F7 on a kind 5 value: slot 1 with the dictionary, slot 0 without.
#[test]
fn f7_kind5_value_that_decodes_short() {
    for (dict, slot) in [(true, 1u16), (false, 0)] {
        let spec = Spec::new(Shape::L0, ValueLayout::Runs, dict);
        let i = packed_store(&spec).first_kind5();
        let fx = packed_store(&spec.plant(i, Plant::LenPlusOne));
        let what = format!("{}: entry {i}", fx.what());
        let r = verify(&fx);
        let p = one(&r, &fx, Rule::F7, &what);
        assert_eq!(
            p.rule.unwrap().slot,
            Some(slot),
            "{what}: slot; {}",
            show(&r)
        );
    }
}

/// F7 for a match that points before the dictionary, on both kinds.
#[test]
fn f7_a_match_before_the_dictionary() {
    for (dict, slot) in [(true, 1u16), (false, 0)] {
        let spec = Spec::new(Shape::L0, ValueLayout::Runs, dict);
        let base = packed_store(&spec);
        for i in [base.first_kind2(), base.first_kind5()] {
            let fx = packed_store(&spec.clone().plant(i, Plant::BadOffset));
            let what = format!("{}: entry {i}", fx.what());
            let r = verify(&fx);
            let p = one(&r, &fx, Rule::F7, &what);
            assert_eq!(p.rule.unwrap().slot, Some(slot), "{what}; {}", show(&r));
        }
    }
}

/// F7 on an ILV table's stream value (kind 5).
#[test]
fn f7_on_an_ilv_stream_value() {
    let spec = Spec::new(Shape::L0, ilv4(), true);
    let i = packed_store(&spec).first_kind5();
    let fx = packed_store(&spec.plant(i, Plant::LenPlusOne));
    let what = format!("{}: entry {i}", fx.what());
    one(&verify(&fx), &fx, Rule::F7, &what);
}

/// F9: the stored bytes are no block: cut to two bytes, or with an op count
/// of 0.
#[test]
fn f9_the_stored_bytes_are_no_block() {
    let base = packed_store(&dict_spec());
    let i = base.first_kind2();
    for plant in [Plant::CutTo2, Plant::NoOps] {
        let fx = packed_store(&dict_spec().plant(i, plant));
        let what = format!("{}: entry {i}, {plant:?}", fx.what());
        let r = verify(&fx);
        let p = one(&r, &fx, Rule::F9, &what);
        // Two bytes and a varint are too few to find their key page by.
        if plant == Plant::NoOps {
            assert_eq!(
                p.rule.unwrap().key_page,
                Some(fx.key_page_of_kind2(i)),
                "{what}: key page; {}",
                show(&r)
            );
        }
    }
}

/// F6: `raw_len` not greater than the stored length, checked before any
/// decode.
#[test]
fn f6_raw_len_not_above_the_stored_length() {
    let fx = packed_store(&dict_spec());
    let i = fx.first_kind2();
    let kp = plant_f6(&fx, i);
    let what = format!("{}: entry {i}", fx.what());
    let r = verify(&fx);
    let p = one(&r, &fx, Rule::F6, &what);
    let f = p.rule.unwrap();
    assert_eq!(
        (f.key_page, f.slot),
        (Some(kp), Some(1)),
        "{what}; {}",
        show(&r)
    );
}

// ───────────────────────────── footer exactness ─────────────────────────────

/// F1 (`codec_mask` exactness): bit 4 set, `packed_raw_bytes` 1 (F16's bound at open), on a table
/// whose key pages are all codec 0. Reported on the footer page; any other problem is F16's (the
/// sum is 0).
#[test]
fn f1_codec_mask_set_with_no_codec_4_key_page() {
    let fs = gluon_storage::fs::SimFs::new();
    {
        let db = gluon_storage::Db::open(
            verify_util::arc(&fs),
            verify_util::dir(),
            opts(ValueLayout::Runs),
        )
        .expect("open");
        let mut b = gluon_storage::WriteBatch::new();
        for i in 0..50 {
            b.put(&key(i), &value(i));
        }
        db.write(&b, true).expect("write");
        db.flush().expect("flush");
        db.close().expect("close");
    }
    let t = verify_util::sim_tables(&fs).remove(0);
    let mut bytes = t.bytes.clone();
    let n = bytes.len();
    {
        let f = &mut bytes[n - 4096..];
        f[F_CODEC_MASK] = 1 << 4;
        put64(f, F_PACKED_RAW, 1);
        verify_util::reseal(f, t.identity().seed());
    }
    let db = verify_util::open(&fs, opts(ValueLayout::Runs)).expect("open");
    verify_util::rewrite(&*verify_util::arc(&fs), &t.path, &bytes);
    let r = no_panic(|| db.verify())
        .unwrap_or_else(|p| panic!("verify panicked: {p}"))
        .unwrap_or_else(|e| panic!("verify: {e}"));
    db.close().expect("close");
    let footer = t.pages() - 1;
    let rules: Vec<_> = r.problems.iter().map(|p| p.rule.clone()).collect();
    assert!(
        r.problems.iter().any(|p| p.file.ends_with(&t.name)
            && p.rule
                .as_ref()
                .is_some_and(|f| f.rule == Rule::F1 && f.page == Some(footer))),
        "want F1 on the footer page {footer}; {}",
        show(&r)
    );
    assert!(
        rules.iter().all(|f| f
            .as_ref()
            .is_some_and(|f| matches!(f.rule, Rule::F1 | Rule::F16))),
        "only F1 and F16; {}",
        show(&r)
    );
}

/// F16 (`packed_raw_bytes` exactness): the footer's sum one more than the
/// value headers'.
#[test]
fn f16_packed_raw_bytes_off_by_one() {
    let fx = packed_store(&dict_spec());
    let prb = fx.table.footer.codec.packed_raw_bytes;
    edit_footer(&fx, |f| put64(f, F_PACKED_RAW, prb + 1));
    let what = fx.what();
    let r = verify(&fx);
    let p = one(&r, &fx, Rule::F16, &what);
    assert_eq!(
        p.rule.unwrap().page,
        Some(fx.table.pages() - 1),
        "{what}: the footer page; {}",
        show(&r)
    );
}

// ───────────────────────────── the dictionary ─────────────────────────────

/// One corrupt dictionary page: verify checks F14 for every slot and names the slot. A byte inside
/// the dictionary's `len` bytes is flipped.
#[test]
fn corrupt_dictionary_page_names_its_slot() {
    let fx = packed_store(&dict_spec());
    let p = dict_page(&fx);
    edit_byte(&fx, p, 100, |b| b ^ 0x20);
    let what = fx.what();
    let r = verify(&fx);
    let first = r
        .problems
        .iter()
        .find(|x| x.file.ends_with(&fx.table.name))
        .unwrap_or_else(|| panic!("{what}: no problem on the table; {}", show(&r)));
    let f = first
        .rule
        .as_ref()
        .unwrap_or_else(|| panic!("{what}: the first problem names no rule; {}", show(&r)));
    assert_eq!(
        (f.rule, f.slot, f.page),
        (Rule::F14, Some(1), Some(p)),
        "{what}: the first problem; {}",
        show(&r)
    );
    assert!(
        r.problems
            .iter()
            .filter(|x| x.rule.as_ref().is_some_and(|f| f.rule == Rule::F14))
            .count()
            == 1,
        "{what}: F14 once for the slot; {}",
        show(&r)
    );
}

/// F14's zero tail: a non-zero byte after the dictionary's `len` bytes in
/// its last page.
#[test]
fn dictionary_zero_tail_names_its_slot() {
    let fx = packed_store(&dict_spec());
    let d = fx.table.footer.codec.dicts[0];
    let last = dict_page(&fx) + (d.len - 1) / 4096;
    let at = (d.len % 4096) as usize;
    assert!(at > 0 && at < 4095, "fixture: the dictionary ends mid-page");
    edit_byte(&fx, last, at + 1, |_| 0x01);
    let what = fx.what();
    let r = verify(&fx);
    let f = r
        .problems
        .iter()
        .find_map(|x| x.rule.clone())
        .unwrap_or_else(|| panic!("{what}: no problem with a rule; {}", show(&r)));
    assert_eq!(
        (f.rule, f.slot, f.page),
        (Rule::F14, Some(1), Some(last)),
        "{what}; {}",
        show(&r)
    );
}

// ───────────────────────────── fsck ─────────────────────────────

/// Copies the SimFs store to a fresh directory under `$TMPDIR`.
struct Disk(PathBuf);

impl Drop for Disk {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn to_disk(fx: &Fixture, tag: &str) -> Disk {
    let dir = std::env::temp_dir().join(format!("gluon-cc-fsck-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");
    let src = verify_util::dir();
    for name in fx.fs.list(src).expect("list") {
        let p = src.join(&name);
        match fx.fs.read_all(&p) {
            Ok(b) => std::fs::write(dir.join(&name), b).expect("write"),
            Err(_) => {
                std::fs::create_dir_all(dir.join(&name)).expect("mkdir sub");
                for sub in fx.fs.list(&p).unwrap_or_default() {
                    if let Ok(b) = fx.fs.read_all(&p.join(&sub)) {
                        std::fs::write(dir.join(&name).join(&sub), b).expect("write sub");
                    }
                }
            }
        }
    }
    // `SimFs` keeps no LOCK file; fsck's read-only open needs one.
    if !dir.join("LOCK").exists() {
        std::fs::write(dir.join("LOCK"), b"").expect("LOCK");
    }
    Disk(dir)
}

fn fsck(dir: &Path, json: bool) -> Output {
    let mut c = Command::new(BIN);
    c.arg(dir);
    if json {
        c.arg("--json");
    }
    c.output().expect("run gluon-fsck")
}

fn out(o: &Output) -> String {
    format!(
        "exit {:?}\n{}\n{}",
        o.status.code(),
        String::from_utf8_lossy(&o.stdout),
        String::from_utf8_lossy(&o.stderr)
    )
}

/// fsck prints the packed count of each table and the F14 rule with its slot, in text and JSON; its
/// exit codes are the usual ones.
#[test]
fn fsck_reports_packed_values_and_the_dictionary_slot() {
    let fx = packed_store(&dict_spec());
    let n = fx.packed().len();
    let clean = to_disk(&fx, "clean");
    let o = fsck(&clean.0, false);
    let s = out(&o);
    assert_eq!(o.status.code(), Some(0), "clean: {s}");
    let line = s
        .lines()
        .find(|l| l.starts_with("table ") && l.contains(&fx.table.name))
        .unwrap_or_else(|| panic!("clean: no table line: {s}"));
    assert!(
        line.split_whitespace()
            .any(|t| t == format!("packed_values={n}")),
        "clean: `packed_values={n}` on {line:?}"
    );
    let o = fsck(&clean.0, true);
    let s = out(&o);
    assert!(
        s.contains(&format!("\"packed_values\":{n}")),
        "clean JSON: `\"packed_values\":{n}`: {s}"
    );

    edit_byte(&fx, dict_page(&fx), 100, |b| b ^ 0x20);
    let bad = to_disk(&fx, "dict");
    let o = fsck(&bad.0, false);
    let s = out(&o);
    assert_eq!(o.status.code(), Some(1), "damaged: {s}");
    assert!(
        s.lines()
            .any(|l| l.starts_with("problem:") && l.contains("[F14") && l.contains("slot=1")),
        "damaged: a problem line with `[F14 .. slot=1`: {s}"
    );
    let o = fsck(&bad.0, true);
    let s = out(&o);
    assert!(
        s.contains("\"rule\":\"F14\"") && s.contains("\"slot\":1"),
        "damaged JSON: `\"rule\":\"F14\"` and `\"slot\":1`: {s}"
    );
}

// ───────────────────────────── never the stored bytes ─────────────────────────────

/// Raw keys and tombstones read the model; a packed key reads its raw value exactly, never its
/// stored bytes; the same through `multi_get`.
#[test]
fn gets_never_return_a_packed_values_stored_bytes() {
    for spec in clean_specs() {
        let fx = packed_store(&spec);
        let what = fx.what();
        let db = fx.open_ok();
        for k in fx.raw_keys().iter().chain(&fx.tomb_keys()) {
            check_get(&db, k, fx.model[k].as_ref(), false, &what);
        }
        for k in fx.packed_keys() {
            check_get(&db, &k, fx.model[&k].as_ref(), false, &what);
        }
        let keys = fx.packed_keys();
        let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
        match no_panic(|| db.multi_get(&refs)).unwrap_or_else(|p| panic!("{what}: {p}")) {
            Ok(vs) => {
                for (k, v) in keys.iter().zip(vs) {
                    assert!(
                        v.as_ref() == fx.model[k].as_ref(),
                        "{what}: multi_get {}: a wrong value",
                        cc_util::show(k)
                    );
                }
            }
            Err(e) => panic!("{what}: multi_get: {e}"),
        }
        db.close().expect("close");
    }
}

/// A scan answers the model's live entries exactly, never a packed value's stored bytes.
#[test]
fn scans_never_return_a_packed_values_stored_bytes() {
    for spec in clean_specs() {
        let fx = packed_store(&spec);
        let what = fx.what();
        let db = fx.open_ok();
        let want: Vec<(Vec<u8>, Vec<u8>)> = fx
            .model
            .iter()
            .filter_map(|(k, v)| v.clone().map(|v| (k.clone(), v)))
            .collect();
        match no_panic(|| db.scan(b"", None, usize::MAX)).unwrap_or_else(|p| panic!("{what}: {p}"))
        {
            Ok(got) => {
                assert_eq!(got.len(), want.len(), "{what}: scan length");
                for (g, w) in got.iter().zip(&want) {
                    assert!(
                        g == w,
                        "{what}: scan entry {}: a wrong value",
                        cc_util::show(&w.0)
                    );
                }
            }
            Err(e) => panic!("{what}: scan: {e}"),
        }
        db.close().expect("close");
    }
}

/// A compaction whose input holds packed values never writes their stored bytes out as values: its
/// inputs are read through the table iterator, which decodes what it visits, so `compact_all`
/// succeeds and every key reads the model exactly, and after a reopen too.
#[test]
fn compaction_never_writes_stored_bytes_as_values() {
    for spec in [
        Spec::new(Shape::L0, ValueLayout::Runs, true),
        Spec::new(Shape::L0, ilv4(), false),
    ] {
        let fx = packed_store(&spec);
        let what = fx.what();
        let db = fx.open_ok();
        no_panic(|| db.compact_all())
            .unwrap_or_else(|p| panic!("{what}: compact_all panicked: {p}"))
            .unwrap_or_else(|e| panic!("{what}: compact_all: {e}"));
        let what = format!("{what}: after compact_all");
        for (k, v) in &fx.model {
            check_get(&db, k, v.as_ref(), false, &what);
        }
        db.close().expect("close");
        let db = fx.open_ok();
        for (k, v) in &fx.model {
            check_get(&db, k, v.as_ref(), false, &format!("{what}, reopened"));
        }
        db.close().expect("close");
    }
}

// ───────────────────────────── damaged pages ─────────────────────────────

/// The file offset of a kind 5 entry's stored bytes, when they lie
/// contiguous in the file and alone there.
fn kind5_at(fx: &Fixture) -> (Ent, usize) {
    let b = &fx.table.bytes;
    for e in fx.packed().into_iter().filter(|e| e.is_kind5()) {
        let Form::Packed { stored, .. } = &e.form else {
            unreachable!()
        };
        let hits: Vec<usize> = b
            .windows(stored.len())
            .enumerate()
            .filter(|(_, w)| *w == &stored[..])
            .map(|(i, _)| i)
            .take(2)
            .collect();
        if hits.len() == 1 {
            return (e.clone(), hits[0]);
        }
    }
    panic!(
        "{}: fixture: no kind 5 value contiguous in the file",
        fx.what()
    )
}

fn has_rule(r: &VerifyReport, rules: &[Rule]) -> bool {
    r.problems
        .iter()
        .any(|p| p.rule.as_ref().is_some_and(|f| rules.contains(&f.rule)))
}

/// A byte flipped in the value page under a kind 5 value (so no `rhash` passes): in its `raw_len`
/// varint (which must not be added to the F16 sum when its page's hash is bad), and in its block.
/// Verify reports the page's checksum (`rhash`) problem and no decode rule (F6, F7, F9: a gathered
/// value over a bad page is not decoded) and no F16 (the footer is intact; the `raw_len` sum is
/// unknown, not wrong). Runs and ILV, with a dictionary and without.
#[test]
fn damaged_value_page_under_a_packed_value_is_its_checksum_alone() {
    for spec in [
        Spec::new(Shape::L0, ValueLayout::Runs, true),
        Spec::new(Shape::L1, ValueLayout::Runs, false),
        Spec::new(Shape::L0, ilv4(), true),
        Spec::new(Shape::L1, ilv4(), false),
    ] {
        for off in [0usize, 4] {
            let fx = packed_store(&spec);
            let (e, at) = kind5_at(&fx);
            let at = at + off;
            edit_byte(&fx, (at / 4096) as u32, at % 4096, |b| b ^ 0x01);
            let what = format!(
                "{}: value page {}, byte {off} of the stored bytes of {}",
                fx.what(),
                at / 4096,
                cc_util::show(&e.key)
            );
            let r = verify(&fx);
            assert!(!r.is_clean(), "{what}: verify is clean");
            assert!(
                r.problems.iter().any(|p| p.kind == ProblemKind::Checksum),
                "{what}: no checksum problem; {}",
                show(&r)
            );
            assert!(
                !has_rule(&r, &[Rule::F16]),
                "{what}: a spurious F16 on an intact footer; {}",
                show(&r)
            );
            assert!(
                !has_rule(&r, &[Rule::F6, Rule::F7, Rule::F9]),
                "{what}: a value over a damaged page was decoded; {}",
                show(&r)
            );
        }
    }
}

/// A damaged key page (a byte of its heap flipped, not resealed) leaves the `raw_len` sum unknown:
/// verify reports the key page and never F16. Runs and ILV.
#[test]
fn damaged_key_page_suppresses_f16() {
    for spec in [
        Spec::new(Shape::L0, ValueLayout::Runs, true),
        Spec::new(Shape::L0, ilv4(), false),
    ] {
        let fx = packed_store(&spec);
        let i = fx.first_kind2();
        let kp = fx.key_page_of_kind2(i);
        edit_byte(&fx, kp, 0x800, |b| b ^ 0x01);
        let what = format!("{}: key page {kp} damaged", fx.what());
        let r = verify(&fx);
        assert!(
            r.problems.iter().any(|p| p.kind == ProblemKind::Checksum),
            "{what}: no checksum problem; {}",
            show(&r)
        );
        assert!(
            !has_rule(&r, &[Rule::F16]),
            "{what}: F16 with a key page unread; {}",
            show(&r)
        );
    }
}

/// A clean L1 + ILV + dictionary store verifies clean and decodes every packed value.
#[test]
fn l1_ilv_dictionary_store_verifies_clean() {
    let fx = packed_store(&Spec::new(Shape::L1, ilv4(), true));
    let what = fx.what();
    let r = verify(&fx);
    assert!(r.is_clean(), "{what}: {}", show(&r));
    assert_eq!(
        packed_values(&r, &fx),
        fx.packed().len() as u64,
        "{what}: packed_values (every packed entry decoded)"
    );
}

#[allow(dead_code)]
fn unused(_: ProblemKind, _: Error) {}

// ───────────────────────────── canaries ─────────────────────────────

/// `RUSTFLAGS='--cfg gluon_canary'`: each planted bug fails its named
/// test; with nothing planted the test passes.
#[cfg(gluon_canary)]
mod canaries {
    use gluon_storage::verify::canary as vc;

    #[track_caller]
    fn verify_canary(c: vc::Canary, name: &str, f: fn()) {
        vc::plant(None);
        if let Err(e) = super::no_panic(f) {
            panic!("{name}: must pass with nothing planted, failed: {e}");
        }
        vc::plant(Some(c));
        let got = super::no_panic(f);
        vc::plant(None);
        assert!(
            got.is_err(),
            "canary {c:?}: must fail {name}, but it passed"
        );
    }

    #[test]
    fn skips_packed_decode() {
        verify_canary(
            vc::Canary::CcSkipsPackedDecode,
            "f7_kind2_value_that_decodes_short",
            super::f7_kind2_value_that_decodes_short,
        );
        verify_canary(
            vc::Canary::CcSkipsPackedDecode,
            "clean_packed_stores_verify_clean_decoding_every_packed_value",
            super::clean_packed_stores_verify_clean_decoding_every_packed_value,
        );
    }

    #[test]
    fn skips_codec_mask_exact() {
        verify_canary(
            vc::Canary::CcSkipsCodecMaskExact,
            "f1_codec_mask_set_with_no_codec_4_key_page",
            super::f1_codec_mask_set_with_no_codec_4_key_page,
        );
    }

    #[test]
    fn skips_packed_raw_exact() {
        verify_canary(
            vc::Canary::CcSkipsPackedRawExact,
            "f16_packed_raw_bytes_off_by_one",
            super::f16_packed_raw_bytes_off_by_one,
        );
    }

    #[test]
    fn skips_dict_check() {
        verify_canary(
            vc::Canary::CcSkipsDictCheck,
            "corrupt_dictionary_page_names_its_slot",
            super::corrupt_dictionary_page_names_its_slot,
        );
    }
}
