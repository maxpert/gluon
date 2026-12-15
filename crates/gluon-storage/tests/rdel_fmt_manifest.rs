//! Slice 049a §4.4 (`the design notes`):
//! manifest tag 8 `AddTable3` (design 05 §2.4).
//!
//! - Round trip: tag 8 records with each `bound_flags`, `entries = 0`,
//!   `rd_covered` 0, 1 and `u64::MAX`, through the writer and `recover`,
//!   byte-equal to the spec encoder (`rdel_fmt_util::tag8`); tag 7 still
//!   written for `rd = None`.
//! - A roll writes tag 8 in the snapshot record and in the carry record,
//!   for each `bound_flags`, and `recover` returns them equal.
//! - Validation, each §2.4 rule: `InvalidArgument` from the writer
//!   (`create` and `append`) with nothing written; `Corruption` from
//!   `recover` of a spec-built manifest.
//! - Recovery's last sequence (`tombstone_only_table_holds_last_seq`).
//!
//! `manifest_crash.rs` gains tag 8 in its spec encoder, its random edits
//! (`crash_cycles_with_tag8`) and `tag8_records_round_trip`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_fmt_util;
mod rdel_util;

use std::sync::Arc;

use gluon_storage::Error;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::manifest::{
    ManifestWriter, TableMeta, TableRd, VersionEdit, VersionState, recover, recover_with_dead,
};

use g3b_util::{IDENT, Tag, dir, dynfs, manifest_name, new_fs, path, table};
use rdel_fmt_util::tag8::{self, Rd8};

fn rd(bound_flags: u8, covered: u64) -> TableRd {
    TableRd {
        bound_flags,
        fragments: 3,
        min_seq: 5,
        max_seq: 40,
        covered,
    }
}

/// A valid tag 8 table `n` with `bound_flags` `flags`, `entries` entries
/// (0: both point sequences 0) and `rd_covered` `covered`.
fn t8(n: u64, flags: u8, entries: u64, covered: u64) -> TableMeta {
    let mut m = table(n, 2, g3b_util::nonce_of(n));
    m.smallest = format!("s{n:04}").into_bytes();
    m.largest = match flags {
        2 => Vec::new(),
        _ => format!("s{n:04}z").into_bytes(),
    };
    m.entries = entries;
    if entries == 0 {
        m.min_seq = 0;
        m.max_seq = 0;
    }
    m.rd = Some(rd(flags, covered));
    m
}

/// Every valid tag 8 shape of §4.4.
fn valid_tag8() -> Vec<(u8, TableMeta)> {
    let mut v = Vec::new();
    let mut n = 100;
    for flags in 0..3u8 {
        for (entries, covered) in [(4, 0), (0, 1), (9, u64::MAX)] {
            if flags == 0 && entries == 0 {
                continue;
            }
            v.push(((n % 3) as u8, t8(n, flags, entries, covered)));
            n += 1;
        }
    }
    // `bound_flags = 0` with smallest = largest (a one-key table).
    let mut m = t8(n, 0, 1, 0);
    m.largest = m.smallest.clone();
    v.push((1, m));
    v
}

/// A snapshot holding `tables` (L0 newest first, deeper levels by
/// smallest).
fn snapshot(tables: &[(u8, TableMeta)]) -> VersionState {
    let depth = tables
        .iter()
        .map(|(l, _)| usize::from(*l) + 1)
        .max()
        .unwrap_or(1);
    let mut levels = vec![Vec::new(); depth];
    for (l, m) in tables {
        levels[usize::from(*l)].push(m.clone());
    }
    levels[0].sort_by_key(|t| std::cmp::Reverse(t.number));
    for lv in levels.iter_mut().skip(1) {
        lv.sort_by(|a, b| a.smallest.cmp(&b.smallest));
    }
    VersionState {
        levels,
        log_number: 1,
        next_file: 10_000,
        last_seq: 1000,
        identity: IDENT,
    }
}

/// Every table of `v` with its level, by number.
fn all(v: &VersionState) -> Vec<(usize, TableMeta)> {
    g3b_util::tables(v).into_values().collect()
}

#[track_caller]
fn contains(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

/// §4.4: tag 8 records through `create` (the snapshot) and `append` (an
/// edit) recover equal, `rd` included; each is written as the spec encodes
/// it; a table with `rd = None` is still tag 7.
#[test]
fn tag8_round_trips_through_the_writer() {
    let tables = valid_tag8();
    let (snap_t, edit_t) = tables.split_at(tables.len() / 2);
    let mut snap_t = snap_t.to_vec();
    let plain = table(50, 1, g3b_util::nonce_of(50));
    snap_t.push((2, plain.clone()));
    let fs = new_fs();
    let mut w = ManifestWriter::create(&dynfs(&fs), dir(), 7, &snapshot(&snap_t))
        .unwrap_or_else(|e| panic!("create with tag 8 tables: {e}"));
    let mut e = VersionEdit::new();
    for (l, m) in edit_t {
        e.add_table(*l, m.clone());
    }
    w.append(&e)
        .unwrap_or_else(|e| panic!("append tag 8 tables: {e}"));
    let v = recover(&dynfs(&fs), dir()).unwrap_or_else(|e| panic!("recover: {e}"));
    let got = all(&v);
    let file = fs.read_all(&path(&manifest_name(7))).unwrap();
    for (l, m) in snap_t.iter().chain(edit_t) {
        assert!(
            got.contains(&(usize::from(*l), m.clone())),
            "table {} at L{l} recovered equal (rd {:?})",
            m.number,
            m.rd
        );
        assert!(
            contains(&file, &tag8::add_tag(*l, m)),
            "table {} is written as the spec encodes it ({})",
            m.number,
            if m.rd.is_some() { "tag 8" } else { "tag 7" }
        );
    }
    assert!(
        !contains(
            &file,
            &tag8::tag8(
                2,
                &TableMeta {
                    rd: Some(rd(0, 0)),
                    ..plain.clone()
                }
            )
        ),
        "a table without rd is not written as tag 8"
    );
}

/// §4.4: a roll writes tag 8 in the snapshot record and in the carry
/// record (`awaiting_deletion`), each `bound_flags`; `recover` and
/// `recover_with_dead` return them equal.
#[test]
fn a_roll_writes_tag8_in_the_snapshot_and_the_carry() {
    let tables = valid_tag8();
    let carried: Vec<(u8, TableMeta)> = (0..3u8)
        .map(|f| (1, t8(900 + u64::from(f), f, if f == 0 { 2 } else { 0 }, 7)))
        .collect();
    let fs = new_fs();
    let mut w = ManifestWriter::create(&dynfs(&fs), dir(), 7, &snapshot(&tables)).unwrap();
    // The carried tables live, then removed and awaiting deletion.
    let mut e = VersionEdit::new();
    for (l, m) in &carried {
        e.add_table(*l, m.clone());
    }
    w.append(&e).unwrap();
    let mut e = VersionEdit::new();
    for (l, m) in &carried {
        e.remove_table(*l, m.number);
    }
    w.append(&e).unwrap();
    w.awaiting_deletion(carried.iter().cloned());
    let levels = snapshot(&tables).levels;
    w.roll(&dynfs(&fs), dir(), 8, 10_000, levels)
        .unwrap_or_else(|e| panic!("roll with tag 8 tables: {e}"));
    let (v, dead) = recover_with_dead(&dynfs(&fs), dir()).unwrap();
    let got = all(&v);
    let file = fs.read_all(&path(&manifest_name(8))).unwrap();
    for (l, m) in &tables {
        assert!(
            got.contains(&(usize::from(*l), m.clone())),
            "snapshot: table {}",
            m.number
        );
        if m.rd.is_some() {
            assert!(
                contains(&file, &tag8::tag8(*l, m)),
                "snapshot: table {} as tag 8",
                m.number
            );
        }
    }
    for (l, m) in &carried {
        assert_eq!(
            dead.get(&m.number),
            Some(&(*l, m.clone())),
            "carry: table {}",
            m.number
        );
        assert!(
            contains(&file, &tag8::tag8(*l, m)),
            "carry: table {} as tag 8",
            m.number
        );
    }
}

/// The invalid tag 8 records of §2.4's validation (and §4.5 "Manifest"):
/// `(what, table)`.
fn invalid_tag8() -> Vec<(&'static str, TableMeta)> {
    let base = t8(300, 1, 4, 0);
    let with = |f: &dyn Fn(&mut TableMeta)| {
        let mut m = base.clone();
        f(&mut m);
        m
    };
    let set = |f: &dyn Fn(&mut TableRd)| {
        let mut m = base.clone();
        f(m.rd.as_mut().unwrap());
        m
    };
    vec![
        ("bound_flags 3", set(&|r| r.bound_flags = 3)),
        ("bound_flags 4", set(&|r| r.bound_flags = 4)),
        ("bound_flags 0x80", set(&|r| r.bound_flags = 0x80)),
        (
            "bound_flags 2 with a non-empty largest",
            set(&|r| r.bound_flags = 2),
        ),
        (
            "bound_flags 1 with smallest = largest",
            with(&|m| m.largest = m.smallest.clone()),
        ),
        (
            "bound_flags 1 with smallest > largest",
            with(&|m| m.largest = b"a".to_vec()),
        ),
        (
            "bound_flags 0 with smallest > largest",
            with(&|m| {
                m.largest = b"a".to_vec();
                m.rd.as_mut().unwrap().bound_flags = 0;
            }),
        ),
        ("rd_fragments 0", set(&|r| r.fragments = 0)),
        (
            "rd_min_seq > rd_max_seq",
            set(&|r| r.min_seq = r.max_seq + 1),
        ),
        ("rd_min_seq 0", set(&|r| r.min_seq = 0)),
        ("rd_max_seq > MAX_SEQ", set(&|r| r.max_seq = MAX_SEQ + 1)),
        (
            "entries 0 with a non-zero min_seq",
            with(&|m| {
                m.entries = 0;
                m.min_seq = 1;
                m.max_seq = 1;
            }),
        ),
        (
            "entries 0 with a non-zero max_seq",
            with(&|m| {
                m.entries = 0;
                m.min_seq = 0;
                m.max_seq = 3;
            }),
        ),
        (
            "entries 0 with bound_flags 0",
            with(&|m| {
                m.entries = 0;
                m.min_seq = 0;
                m.max_seq = 0;
                m.rd.as_mut().unwrap().bound_flags = 0;
            }),
        ),
    ]
}

/// §4.4: the writer refuses each invalid tag 8 record with
/// `InvalidArgument` and writes nothing: in `create`'s snapshot (no file)
/// and in an `append` (the file unchanged). The control appends.
#[test]
fn the_writer_refuses_invalid_tag8() {
    let good = t8(300, 1, 4, 0);
    let fs = new_fs();
    let mut w = ManifestWriter::create(&dynfs(&fs), dir(), 7, &snapshot(&[])).unwrap();
    for (i, (what, m)) in invalid_tag8().into_iter().enumerate() {
        let n = 20 + i as u64;
        match ManifestWriter::create(&dynfs(&fs), dir(), n, &snapshot(&[(1, m.clone())])) {
            Err(Error::InvalidArgument(_)) => {}
            other => panic!(
                "create, {what}: expected InvalidArgument, got {:?}",
                other.map(|_| ())
            ),
        }
        assert!(
            !fs.exists(&path(&manifest_name(n))),
            "create, {what}: a file was written"
        );
        let before = fs.read_all(&path(&manifest_name(7))).unwrap();
        let mut e = VersionEdit::new();
        e.add_table(1, m);
        match w.append(&e) {
            Err(Error::InvalidArgument(_)) => {}
            other => panic!("append, {what}: expected InvalidArgument, got {other:?}"),
        }
        assert!(
            fs.read_all(&path(&manifest_name(7))).unwrap() == before,
            "append, {what}: the manifest changed"
        );
    }
    let mut e = VersionEdit::new();
    e.add_table(1, good);
    w.append(&e)
        .unwrap_or_else(|e| panic!("control: a valid tag 8 after the refusals: {e}"));
}

/// The raw fields of `m`'s `rd`.
fn rd8(m: &TableMeta) -> Rd8 {
    let r = m.rd.unwrap();
    Rd8 {
        bound_flags: r.bound_flags,
        fragments: r.fragments,
        min_seq: r.min_seq,
        max_seq: r.max_seq,
        covered: r.covered,
    }
}

/// A store whose manifest is the empty snapshot, then one edit holding the
/// raw tag 8 record `raw`.
fn spec_store(raw: Vec<u8>) -> SimFs {
    let edits = vec![
        vec![
            Tag::Ident(IDENT),
            Tag::LogNumber(1),
            Tag::NextFile(10_000),
            Tag::LastSeq(1000),
        ],
        vec![Tag::Raw(raw)],
    ];
    let b = g3b_util::manifest_with_nonce(7, 0x1234, &edits);
    g3b_util::build_store(7, &b.bytes)
}

/// §4.4: `recover` of a spec-built manifest holding each invalid tag 8
/// record is `Corruption`, never a panic. The control recovers equal.
#[test]
fn recover_refuses_invalid_tag8() {
    let good = t8(300, 1, 4, 0);
    let v = recover(&dynfs(&spec_store(tag8::tag8(1, &good))), dir())
        .unwrap_or_else(|e| panic!("control: {e}"));
    assert_eq!(all(&v), vec![(1, good)], "control");
    for (what, m) in invalid_tag8() {
        let fs = spec_store(tag8::tag8_raw(1, &m, rd8(&m)));
        let r = g3a_util::no_panic(|| recover(&dynfs(&fs), dir()))
            .unwrap_or_else(|p| panic!("{what}: recover panicked: {p}"));
        match r {
            Err(Error::Corruption(_)) => {}
            other => panic!("{what}: expected Corruption, got {:?}", other.map(|_| ())),
        }
    }
    // A tag 8 record cut at every byte of its five fields.
    let full = tag8::tag8(1, &t8(301, 2, 0, u64::MAX));
    for cut in full.len() - 29..full.len() {
        let fs = spec_store(full[..cut].to_vec());
        match g3a_util::no_panic(|| recover(&dynfs(&fs), dir())).unwrap() {
            Err(Error::Corruption(_)) => {}
            other => panic!(
                "tag 8 cut at {cut}: expected Corruption, got {:?}",
                other.map(|_| ())
            ),
        }
    }
}

/// §4.4: recovery's last sequence counts `rd_max_seq`.
#[test]
fn tombstone_only_table_holds_last_seq() {
    rdel_fmt_util::named::tombstone_only_table_holds_last_seq();
}

/// The writer accepts any `rd_covered` (a hint) and recovers it exactly.
#[test]
fn rd_covered_is_any_value() {
    for covered in [0, 1, 0x8000_0000_0000_0000, u64::MAX] {
        let m = t8(400, 1, 4, covered);
        let fs = new_fs();
        let _w = ManifestWriter::create(&dynfs(&fs), dir(), 7, &snapshot(&[(3, m.clone())]))
            .unwrap_or_else(|e| panic!("rd_covered {covered}: {e}"));
        let v = recover(&(Arc::new(fs.clone()) as Arc<dyn Fs>), dir()).unwrap();
        assert_eq!(all(&v), vec![(3, m)], "rd_covered {covered}");
    }
}
