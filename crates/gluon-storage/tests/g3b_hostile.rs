//! Slice 039 (G3b) acceptance 1 and 3: design 03 §11.1's hostile manifests,
//! each with valid checksums, and the refusal of an M0 manifest (no
//! `Identity`).
//!
//! - Through `manifest::recover`, on manifests built by the spec encoder
//!   (`tests/g3b_util`): a second `Identity` (same uuid, in record 0 and in
//!   a later record), a changed uuid (and shard), a misplaced `Identity`, a
//!   missing one (tag 4 or tag 7 tables), tag 4 after an `Identity`, and a
//!   falling `NextFile`. Each is `Corruption` whose message names the rule,
//!   and recovery writes nothing. Each has a valid control that recovers.
//! - Through `Db::open`, read-write and read-only, on stores the engine
//!   built and whose manifest is then rewritten in place (same number and
//!   nonce, valid checksums): the same cases, and the M0 form of the store
//!   (acceptance 3). Each open is `Corruption` naming the rule and leaves
//!   `CURRENT`, the manifests, the tables and the WAL as they were.
//!
//! "Naming the rule" is checked loosely, on the lower-cased message: an
//! `Identity` case must mention "identity" (a changed uuid: "identity" or
//! "uuid"), tag 4 "tag 4" or "addtable", and `NextFile` "nextfile" or
//! "next_file". The slice fixes no wording.
//!
//! Decisions the spec left open (see the red report):
//! - "A changed uuid" inside one manifest can only be a second `Identity`
//!   with another uuid; it is tested as such, in record 0 and later.
//! - A falling `NextFile` is tested across records only (the net-of-edit
//!   question inside one edit is left open, as for `LastSeq`); an equal
//!   `NextFile` is valid.
//! - Tag 6's `u32` at 0x14 must be zero.

mod g3b_util;

use gluon_storage::Db;
use gluon_storage::manifest::Identity;

use g3b_util::*;

const IDENT_WORDS: &[&str] = &["identity"];
const UUID_WORDS: &[&str] = &["identity", "uuid"];
const TAG4_WORDS: &[&str] = &["tag 4", "addtable"];
const NEXT_FILE_WORDS: &[&str] = &["nextfile", "next_file"];

fn changed(id: &Identity) -> Identity {
    Identity {
        store_uuid: OTHER_UUID,
        ..*id
    }
}

fn changed_shard(id: &Identity) -> Identity {
    Identity {
        origin_shard: id.origin_shard ^ 1,
        ..*id
    }
}

/// A valid snapshot: `Identity` first, tables 5 (L0) and 6 (L1) as tag 7.
fn snap() -> Vec<Tag> {
    vec![
        Tag::Ident(IDENT),
        Tag::LogNumber(3),
        Tag::NextFile(0x20),
        Tag::LastSeq(100),
        Tag::Add2(0, table(5, 1, nonce_of(5))),
        Tag::Add2(1, table(6, 2, nonce_of(6))),
    ]
}

/// The snapshot without its `Identity`.
fn snap_without_ident() -> Vec<Tag> {
    snap()[1..].to_vec()
}

/// Recovery of `edits` (as manifest 9) is `Corruption` naming `words`, as
/// the final record and, with a valid record after it, mid-file; the
/// directory is left as it was.
fn expect_hostile(edits: &[Vec<Tag>], words: &[&str], what: &str) {
    for last in [true, false] {
        let mut e = edits.to_vec();
        if !last {
            e.push(vec![Tag::LogNumber(0x1234)]);
        }
        let fs = build_store(9, &manifest(9, &e).bytes);
        let before = dir_image(&fs);
        let ctx = format!("{what} (a valid record after it: {})", !last);
        expect_corruption_naming(&recover_fs(&fs), words, &ctx);
        assert!(dir_image(&fs) == before, "{ctx}: recovery wrote");
    }
}

// ---------------------------------------------------------------------------
// Controls

/// The valid neighbours of the hostile cases recover: the identity, every
/// table's nonce, uuid and shard, and an equal or rising `NextFile`.
#[test]
fn valid_controls_recover() {
    let edits = vec![
        snap(),
        vec![Tag::NextFile(0x20)],
        vec![
            Tag::NextFile(0x21),
            Tag::Add2(2, table(0x20, 3, nonce_of(0x20))),
        ],
        vec![Tag::Remove(0, 5)],
    ];
    let fs = build_store(9, &manifest(9, &edits).bytes);
    let v = recover_fs(&fs).unwrap_or_else(|e| panic!("control: {e}"));
    assert_eq!(v.identity, IDENT);
    assert_eq!(v.next_file, 0x21);
    let t = tables(&v);
    assert_eq!(t.keys().copied().collect::<Vec<_>>(), vec![6, 0x20]);
    assert_eq!(origin(&t[&6].1), (nonce_of(6), IDENT.store_uuid, 0));
    assert_eq!(origin(&t[&0x20].1), (nonce_of(0x20), IDENT.store_uuid, 0));
}

/// A table inherited from another store (another uuid and shard, design 03
/// §11.1) is not hostile: it recovers with its own origin.
#[test]
fn table_from_another_store_is_accepted() {
    let mut t = table(0x20, 1, 0x55);
    t.store_uuid = OTHER_UUID;
    t.origin_shard = 7;
    let edits = vec![snap(), vec![Tag::Add2(3, t.clone()), Tag::NextFile(0x21)]];
    let fs = build_store(9, &manifest(9, &edits).bytes);
    let v = recover_fs(&fs).unwrap_or_else(|e| panic!("inherited table: {e}"));
    assert_eq!(tables(&v)[&0x20].1, t);
    assert_eq!(v.identity, IDENT);
}

// ---------------------------------------------------------------------------
// Hostile manifests through recover

#[test]
fn second_identity_is_corruption() {
    let mut s = snap();
    s.push(Tag::Ident(IDENT));
    expect_hostile(&[s], IDENT_WORDS, "a second Identity in record 0");
    expect_hostile(
        &[snap(), vec![Tag::Ident(IDENT)]],
        IDENT_WORDS,
        "a second Identity as record 1",
    );
    expect_hostile(
        &[
            snap(),
            vec![Tag::LogNumber(4)],
            vec![Tag::LastSeq(101), Tag::Ident(IDENT)],
        ],
        IDENT_WORDS,
        "a second Identity inside record 2",
    );
}

#[test]
fn changed_uuid_is_corruption() {
    for (what, other) in [("uuid", changed(&IDENT)), ("shard", changed_shard(&IDENT))] {
        let mut s = snap();
        s.push(Tag::Ident(other));
        expect_hostile(&[s], UUID_WORDS, &format!("a changed {what} in record 0"));
        expect_hostile(
            &[snap(), vec![Tag::Ident(other)]],
            UUID_WORDS,
            &format!("a changed {what} as record 1"),
        );
    }
}

#[test]
fn misplaced_identity_is_corruption() {
    let mut s = snap_without_ident();
    s.insert(1, Tag::Ident(IDENT));
    expect_hostile(&[s], IDENT_WORDS, "Identity second in record 0");
    let mut s = snap_without_ident();
    s.push(Tag::Ident(IDENT));
    expect_hostile(&[s], IDENT_WORDS, "Identity last in record 0");
    expect_hostile(
        &[snap_without_ident(), vec![Tag::Ident(IDENT)]],
        IDENT_WORDS,
        "Identity only in record 1",
    );
}

#[test]
fn missing_identity_is_corruption() {
    expect_hostile(
        &[snap_without_ident()],
        IDENT_WORDS,
        "no Identity, tables as tag 7",
    );
    // The M0 form: no Identity, tables as tag 4.
    let m0: Vec<Tag> = snap_without_ident()
        .into_iter()
        .map(|t| match t {
            Tag::Add2(l, m) => Tag::Add4(l, m),
            t => t,
        })
        .collect();
    expect_hostile(std::slice::from_ref(&m0), IDENT_WORDS, "an M0 manifest");
    expect_hostile(
        &[m0, vec![Tag::LogNumber(4)]],
        IDENT_WORDS,
        "an M0 manifest with an edit",
    );
    expect_hostile(
        &[vec![Tag::LogNumber(0), Tag::NextFile(2), Tag::LastSeq(0)]],
        IDENT_WORDS,
        "an empty M0 snapshot",
    );
}

#[test]
fn tag_4_after_identity_is_corruption() {
    let mut s = snap();
    s.push(Tag::Add4(2, table(7, 1, 0)));
    expect_hostile(&[s], TAG4_WORDS, "tag 4 in the snapshot after Identity");
    expect_hostile(
        &[snap(), vec![Tag::Add4(2, table(7, 1, 0))]],
        TAG4_WORDS,
        "tag 4 in a later record",
    );
    expect_hostile(
        &[
            snap(),
            vec![Tag::Remove(0, 5), Tag::Add4(1, table(5, 1, 0))],
        ],
        TAG4_WORDS,
        "tag 4 in a move",
    );
}

#[test]
fn falling_next_file_is_corruption() {
    expect_hostile(
        &[snap(), vec![Tag::NextFile(0x1f)]],
        NEXT_FILE_WORDS,
        "NextFile 0x20 then 0x1f",
    );
    expect_hostile(
        &[snap(), vec![Tag::NextFile(0x30)], vec![Tag::NextFile(0)]],
        NEXT_FILE_WORDS,
        "NextFile 0x30 then 0",
    );
    expect_hostile(
        &[
            snap(),
            vec![Tag::Add2(2, table(0x21, 1, 1)), Tag::NextFile(0x22)],
            vec![Tag::LastSeq(200), Tag::NextFile(0x21)],
        ],
        NEXT_FILE_WORDS,
        "NextFile 0x22 then 0x21 beside other tags",
    );
}

/// Decision: the `u32` at 0x14 of tag 6 is zero; anything else is
/// `Corruption`.
#[test]
fn identity_reserved_field_must_be_zero() {
    for v in [1u32, 0x8000_0000, u32::MAX] {
        let mut s = vec![Tag::Raw(ident_bytes(&IDENT, v))];
        s.extend(snap_without_ident());
        expect_hostile(&[s], IDENT_WORDS, &format!("Identity reserved {v:#x}"));
    }
}

// ---------------------------------------------------------------------------
// Through Db::open, read-write and read-only

/// A store the engine built: flushed tables, a compaction, a closed store.
fn engine_store() -> gluon_storage::fs::SimFs {
    let fs = new_fs();
    let db = Db::open(dynfs(&fs), dir(), opts()).unwrap_or_else(|e| panic!("fixture: open: {e}"));
    for i in 0..60u64 {
        db.put(&key(i, 100), &i.to_le_bytes()).unwrap();
        if i % 10 == 9 {
            db.flush().unwrap();
        }
    }
    db.compact_all().unwrap();
    db.put(b"tail", b"in the wal").unwrap();
    db.close().unwrap();
    fs
}

/// `Db::open`, read-write and read-only, of the engine's store after
/// `hostile` rewrote its manifest, is `Corruption` naming `words`, and
/// leaves the store's files as they were.
fn expect_open_refused(hostile: impl Fn(&mut Vec<Vec<Tag>>), words: &[&str], what: &str) {
    for ro in [false, true] {
        let fs = engine_store();
        rewrite_manifest(&fs, &hostile);
        let before = store_files(&fs);
        let o = if ro { read_only(opts()) } else { opts() };
        let ctx = format!("{what}, read-only: {ro}");
        let r = Db::open(dynfs(&fs), dir(), o).map(drop);
        expect_corruption_naming(&r, words, &ctx);
        assert!(
            store_files(&fs) == before,
            "{ctx}: the refused open changed the store's files"
        );
    }
}

/// Acceptance 3: an M0 manifest (no `Identity`, tables as tag 4) is
/// refused with `Corruption`, read-write and read-only.
#[test]
fn open_refuses_an_m0_store() {
    expect_open_refused(|e| to_m0(e), IDENT_WORDS, "an M0 manifest");
}

/// The engine's own store opens, read-write and read-only, and its
/// manifest starts with an `Identity`: the fixture for the cases below.
#[test]
fn open_accepts_the_engines_store() {
    let fs = engine_store();
    let (_, _, b) = current_manifest(&fs);
    let m = parse_strict(&b).unwrap_or_else(|e| panic!("the engine's manifest: {e}"));
    check_identity_placement(&m).unwrap_or_else(|e| panic!("the engine's manifest: {e}"));
    Db::open(dynfs(&fs), dir(), read_only(opts()))
        .unwrap_or_else(|e| panic!("read-only open: {e}"))
        .close()
        .unwrap();
    Db::open(dynfs(&fs), dir(), opts())
        .unwrap_or_else(|e| panic!("read-write open: {e}"))
        .close()
        .unwrap();
}

#[test]
fn open_refuses_a_second_identity() {
    expect_open_refused(
        |e| {
            let id = ident_of(e);
            e[0].push(Tag::Ident(id));
        },
        IDENT_WORDS,
        "a second Identity in record 0",
    );
    expect_open_refused(
        |e| {
            let id = ident_of(e);
            e.push(vec![Tag::Ident(id)]);
        },
        IDENT_WORDS,
        "a second Identity in a later record",
    );
}

#[test]
fn open_refuses_a_changed_uuid() {
    expect_open_refused(
        |e| {
            let id = ident_of(e);
            e.push(vec![Tag::Ident(changed(&id))]);
        },
        UUID_WORDS,
        "a changed uuid",
    );
}

#[test]
fn open_refuses_a_misplaced_identity() {
    expect_open_refused(
        |e| {
            let id = ident_of(e);
            e[0].remove(0);
            e[0].insert(1, Tag::Ident(id));
        },
        IDENT_WORDS,
        "Identity second in record 0",
    );
}

/// The first table the manifest adds (tag 7), wherever it is, is rewritten
/// as tag 4. A new store's record 0 is `Identity, LogNumber, NextFile,
/// LastSeq` only, and its tables arrive in later records (flushes and the
/// compaction), so the rewritten table is usually in a later record; it is
/// after the `Identity` either way.
#[test]
fn open_refuses_tag_4_after_identity() {
    expect_open_refused(
        |e| {
            ident_of(e);
            let (r, i) = e
                .iter()
                .enumerate()
                .find_map(|(r, rec)| {
                    rec.iter()
                        .position(|t| matches!(t, Tag::Add2(..)))
                        .map(|i| (r, i))
                })
                .expect("fixture: the engine's manifest adds a table (tag 7)");
            if let Tag::Add2(l, m) = e[r][i].clone() {
                e[r][i] = Tag::Add4(l, m);
            }
        },
        TAG4_WORDS,
        "a table added as tag 4 after Identity",
    );
}

#[test]
fn open_refuses_a_falling_next_file() {
    expect_open_refused(
        |e| {
            ident_of(e);
            let top = e
                .iter()
                .flatten()
                .filter_map(|t| match t {
                    Tag::NextFile(n) => Some(*n),
                    _ => None,
                })
                .max()
                .expect("fixture: a NextFile");
            e.push(vec![Tag::NextFile(top - 1)]);
        },
        NEXT_FILE_WORDS,
        "a falling NextFile",
    );
}
