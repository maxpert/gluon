//! Slice 039 (G3b, `the design notes`): the
//! bytes of manifest tags 6 `Identity` and 7 `AddTable2` (design 03 §11.1),
//! through `manifest::ManifestWriter` and `manifest::recover`.
//!
//! - Golden: a fixed snapshot and edits, written with a fixed nonce, equal
//!   the spec encoding (`tests/g3b_util`) byte for byte, and the file's
//!   XXH3 is pinned.
//! - Round trips: the identity and every table's nonce, uuid, shard and
//!   page count, at their extremes; keys of `FF` bytes and of the maximum
//!   length.
//! - Writer rules: `Identity` first in record 0 and nowhere else; tables
//!   with tag 7 only; a falling `NextFile` refused; a size that does not
//!   fit `u32` pages refused.
//! - The accessors: `Identity::generate`, `VersionState::table_nonce`,
//!   `ManifestWriter::identity`.
//! - Corruption: malformed tag 6 and 7 payloads with valid checksums, and
//!   every truncation and byte flip of a tag 6/7 manifest, are an `Err`
//!   (or a torn tail), never a panic.
//!
//! Decisions the spec left open, made here (see the red report):
//! - `size` is recorded as `ceil(size / 4096)` pages and recovered as
//!   `pages * 4096`; a size above `u32::MAX` pages is `InvalidArgument`.
//! - `store_uuid` is two draws: the first in bytes 0..8, the second in
//!   8..16, each little-endian.
//! - Tag 6's `u32` at 0x14 must be zero (`Corruption` otherwise).
//! - The writer refuses an edit whose `NextFile` is below the version's
//!   (`InvalidArgument`, as for every edit replay would reject).

mod g3b_util;
#[path = "rdel_fmt_util/tag8.rs"]
mod tag8;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};

use gluon_storage::Error;
use gluon_storage::fs::{CrashKind, Fs, SimRng};
use gluon_storage::manifest::{
    Identity, ManifestWriter, TableMeta, TableRd, VersionEdit, VersionState, recover_with_dead,
};

use g3b_util::*;

/// The header nonce the golden test fixes through `Fs::nonce`.
const GOLDEN_NONCE: u64 = 0x0123_4567_89ab_cdef;
/// The golden manifest's number.
const GOLDEN_NUMBER: u64 = 0x31;
/// XXH3-64 (seed 0) of the golden manifest file.
const GOLDEN_FILE_XXH3: u64 = 0xa4bb_c001_b833_9f21;
/// XXH3-64 (seed 0) of its record 0 payload (the snapshot).
const GOLDEN_SNAPSHOT_XXH3: u64 = 0xdc96_04b4_9875_87b1;

const MAX_KEY_LEN: usize = 1024;

fn golden_identity() -> Identity {
    Identity {
        store_uuid: *b"g3b-golden-uuid!",
        origin_shard: 0,
        writer_epoch: 0,
    }
}

/// Tables with extreme fields: 0 pages, `u32::MAX` pages, nonce 0 and
/// `u64::MAX`, empty and all-`FF` keys of the maximum length, and one
/// inherited from another store (another uuid and shard).
fn golden_snapshot() -> VersionState {
    let id = golden_identity();
    let mut t5 = table(5, 0, 0);
    t5.smallest = Vec::new();
    t5.largest = vec![0xFF; MAX_KEY_LEN];
    t5.store_uuid = id.store_uuid;
    let mut t6 = table(6, u32::MAX, u64::MAX);
    t6.smallest = vec![0xFF; MAX_KEY_LEN];
    t6.largest = vec![0xFF; MAX_KEY_LEN];
    t6.store_uuid = id.store_uuid;
    let mut t7 = table(7, 3, 0x7777);
    t7.store_uuid = OTHER_UUID;
    t7.origin_shard = 9;
    VersionState {
        levels: vec![vec![t5], vec![], vec![t6, t7]],
        log_number: 3,
        next_file: 0x30,
        last_seq: 100,
        identity: id,
    }
}

fn golden_edits() -> Vec<Vec<Tag>> {
    let id = golden_identity();
    let mut t8 = table(8, 1, nonce_of(8));
    t8.store_uuid = id.store_uuid;
    let mut t9 = table(9, 2, nonce_of(9));
    t9.store_uuid = id.store_uuid;
    vec![
        vec![Tag::Add2(0, t8), Tag::NextFile(0x32), Tag::LastSeq(200)],
        vec![
            Tag::Remove(0, 5),
            Tag::Add2(1, t9),
            Tag::LogNumber(4),
            Tag::NextFile(0x32),
        ],
    ]
}

/// The snapshot as the spec encodes it: `Identity`, `LogNumber`,
/// `NextFile`, `LastSeq`, then `AddTable2` by `(level, number)`.
fn snapshot_tags(v: &VersionState) -> Vec<Tag> {
    let mut t = vec![
        Tag::Ident(v.identity),
        Tag::LogNumber(v.log_number),
        Tag::NextFile(v.next_file),
        Tag::LastSeq(v.last_seq),
    ];
    let mut all: Vec<(u8, TableMeta)> = Vec::new();
    for (l, ts) in v.levels.iter().enumerate() {
        for m in ts {
            all.push((l as u8, m.clone()));
        }
    }
    all.sort_by_key(|(l, m)| (*l, m.number));
    t.extend(all.into_iter().map(|(l, m)| Tag::Add2(l, m)));
    t
}

fn edit_of(tags: &[Tag]) -> VersionEdit {
    let mut e = VersionEdit::new();
    for t in tags {
        match t {
            Tag::LogNumber(v) => e.log_number(*v),
            Tag::NextFile(v) => e.next_file(*v),
            Tag::LastSeq(v) => e.last_seq(*v),
            Tag::Add2(l, m) => e.add_table(*l, m.clone()),
            Tag::Remove(l, n) => e.remove_table(*l, *n),
            other => panic!("fixture: {other:?} is not a VersionEdit tag"),
        };
    }
    e
}

/// `fs` with its `Fs::nonce` fixed to `nonce`.
fn fixed_nonce(fs: &gluon_storage::fs::SimFs, nonce: u64) -> Arc<dyn Fs> {
    Arc::new(ScriptedNonceFs {
        inner: fs.clone(),
        script: Mutex::new(vec![nonce; 64]),
    })
}

/// All tables of `v` sorted by number, for comparisons.
fn metas(v: &VersionState) -> Vec<(usize, TableMeta)> {
    tables(v).into_values().collect()
}

// ---------------------------------------------------------------------------
// Golden bytes

/// Pins the spec encoding of the golden data itself (passes before the
/// implementation exists): tag 6 is 33 bytes, tag 7's fixed part is in the
/// order of design 03 §11.1, and the fingerprints are stable.
#[test]
fn spec_encoding_of_tags_6_and_7() {
    let id = golden_identity();
    let p = payload(&[Tag::Ident(id)]);
    assert_eq!(p.len(), 33);
    assert_eq!(p[0], 6);
    assert_eq!(&p[1..17], b"g3b-golden-uuid!");
    assert_eq!(&p[17..33], &[0u8; 16]);

    let mut m = table(0x0102, 2, 0x1122_3344_5566_7788);
    m.store_uuid = [0xAB; 16];
    m.origin_shard = 0x0506_0708;
    m.smallest = b"k".to_vec();
    m.largest = Vec::new();
    m.min_seq = 9;
    m.max_seq = 10;
    m.entries = 11;
    let p = payload(&[Tag::Add2(3, m)]);
    let want: Vec<u8> = [
        &[7u8, 3][..],
        &0x0102u64.to_le_bytes(),
        &2u32.to_le_bytes(),
        &0x1122_3344_5566_7788u64.to_le_bytes(),
        &[0xAB; 16],
        &0x0506_0708u32.to_le_bytes(),
        &[1, b'k', 0],
        &9u64.to_le_bytes(),
        &10u64.to_le_bytes(),
        &11u64.to_le_bytes(),
    ]
    .concat();
    assert_eq!(p, want);

    let mut edits = vec![snapshot_tags(&golden_snapshot())];
    edits.extend(golden_edits());
    let g = manifest_with_nonce(GOLDEN_NUMBER, GOLDEN_NONCE, &edits);
    let (s, e) = g.recs[0];
    let fingerprints = [xxh3(&g.bytes, 0), xxh3(&g.bytes[s + FRAME..e], 0)];
    assert_eq!(
        fingerprints,
        [GOLDEN_FILE_XXH3, GOLDEN_SNAPSHOT_XXH3],
        "spec encoding fingerprints (file, snapshot payload) changed: {fingerprints:#018x?}"
    );
}

/// The writer's bytes with the nonce fixed: the spec encoding exactly
/// (Identity first in record 0, tables as tag 7), and the pinned XXH3.
#[test]
fn writer_golden_bytes() {
    let fs = new_fs();
    let fixed = fixed_nonce(&fs, GOLDEN_NONCE);
    let mut w = ManifestWriter::create(&fixed, dir(), GOLDEN_NUMBER, &golden_snapshot())
        .unwrap_or_else(|e| panic!("create the golden manifest: {e}"));
    for e in golden_edits() {
        w.append(&edit_of(&e))
            .unwrap_or_else(|err| panic!("append {e:?}: {err}"));
    }
    let file = fs.read_all(&path(&manifest_name(GOLDEN_NUMBER))).unwrap();
    let got = parse_strict(&file).unwrap_or_else(|e| panic!("the writer's file: {e}"));
    assert_eq!(
        got.records[0].tags,
        snapshot_tags(&golden_snapshot()),
        "the snapshot record (Identity first, then the pinned order, tables as tag 7)"
    );
    let mut edits = vec![snapshot_tags(&golden_snapshot())];
    edits.extend(golden_edits());
    let want = manifest_with_nonce(GOLDEN_NUMBER, GOLDEN_NONCE, &edits);
    assert!(
        file == want.bytes,
        "the writer's file differs from the spec encoding of the golden data"
    );
    assert_eq!(xxh3(&file, 0), GOLDEN_FILE_XXH3, "golden file fingerprint");
}

/// The spec-built golden manifest recovers to its identity and tables.
#[test]
fn reader_reads_the_golden_manifest() {
    let mut edits = vec![snapshot_tags(&golden_snapshot())];
    edits.extend(golden_edits());
    let fs = build_store(
        GOLDEN_NUMBER,
        &manifest_with_nonce(GOLDEN_NUMBER, GOLDEN_NONCE, &edits).bytes,
    );
    let v = recover_fs(&fs).unwrap_or_else(|e| panic!("recover the golden manifest: {e}"));
    assert_eq!(v.identity, golden_identity(), "identity");
    let id = golden_identity();
    let mut want = golden_snapshot();
    want.levels[0].clear();
    let mut t8 = table(8, 1, nonce_of(8));
    t8.store_uuid = id.store_uuid;
    let mut t9 = table(9, 2, nonce_of(9));
    t9.store_uuid = id.store_uuid;
    want.levels[0].push(t8);
    want.levels[1].push(t9);
    want.log_number = 4;
    want.next_file = 0x32;
    want.last_seq = 200;
    assert_eq!(
        metas(&v),
        metas(&want),
        "tables, with nonce, uuid and shard"
    );
    assert_eq!(
        (v.log_number, v.next_file, v.last_seq),
        (4, 0x32, 200),
        "scalars"
    );
}

// ---------------------------------------------------------------------------
// Round trips

/// Identity fields at their extremes survive create, recover, crash.
#[test]
fn identity_round_trips_at_extremes() {
    for id in [
        Identity {
            store_uuid: [0; 16],
            origin_shard: 0,
            writer_epoch: 0,
        },
        Identity {
            store_uuid: [0xFF; 16],
            origin_shard: u32::MAX,
            writer_epoch: u64::MAX,
        },
        IDENT,
    ] {
        let fs = new_fs();
        let snap = VersionState {
            next_file: 2,
            identity: id,
            ..VersionState::default()
        };
        ManifestWriter::create(&dynfs(&fs), dir(), 1, &snap).unwrap();
        let (_, _, b) = current_manifest(&fs);
        let m = parse_strict(&b).unwrap_or_else(|e| panic!("{id:?}: {e}"));
        assert_eq!(
            check_identity_placement(&m),
            Ok(id),
            "{id:?}: the writer's identity"
        );
        for kind in [CrashKind::Process, CrashKind::PowerLoss] {
            let img = fs.crash(kind, &mut SimRng::new(7));
            assert_eq!(recover_fs(&img).unwrap().identity, id, "{kind:?}");
        }
    }
}

/// Every table field of tag 7 round trips through the snapshot and an
/// edit, with nonces at 0 and `u64::MAX`, pages at 0 and `u32::MAX`, and a
/// table from another store.
#[test]
fn tag_7_fields_round_trip() {
    let snap = golden_snapshot();
    let fs = new_fs();
    let mut w = ManifestWriter::create(&dynfs(&fs), dir(), 0x31, &snap).unwrap();
    let mut t = table(0x40, u32::MAX, u64::MAX);
    t.store_uuid = OTHER_UUID;
    t.origin_shard = u32::MAX;
    t.smallest = vec![0xFF; MAX_KEY_LEN - 1];
    t.largest = vec![0xFF; MAX_KEY_LEN];
    let mut e = VersionEdit::new();
    e.add_table(4, t.clone()).next_file(0x41);
    w.append(&e).unwrap();
    let v = recover_fs(&fs).unwrap();
    let mut want = snap.clone();
    want.levels.resize(5, Vec::new());
    want.levels[4].push(t);
    assert_eq!(metas(&v), metas(&want));
    assert_eq!(v.identity, snap.identity);
}

/// Sizes go to whole pages: a multiple of 4096 round trips exactly, a size
/// inside a page rounds up (decision: `ceil`), and a size above `u32::MAX`
/// pages is `InvalidArgument`, in `create` and in `append`, with nothing
/// written.
#[test]
fn size_is_recorded_in_whole_pages() {
    for (size, want) in [
        (0u64, 0u64),
        (1, PAGE),
        (PAGE, PAGE),
        (PAGE + 1, 2 * PAGE),
        (u64::from(u32::MAX) * PAGE, u64::from(u32::MAX) * PAGE),
    ] {
        let fs = new_fs();
        let mut t = table(5, 0, 1);
        t.size = size;
        let snap = VersionState {
            levels: vec![vec![t.clone()]],
            next_file: 6,
            identity: IDENT,
            ..VersionState::default()
        };
        ManifestWriter::create(&dynfs(&fs), dir(), 9, &snap).unwrap();
        let v = recover_fs(&fs).unwrap();
        assert_eq!(v.levels[0][0].size, want, "size {size}");
    }
    for size in [u64::from(u32::MAX) * PAGE + 1, u64::MAX] {
        let mut t = table(5, 0, 1);
        t.size = size;
        let fs = new_fs();
        let snap = VersionState {
            levels: vec![vec![t.clone()]],
            next_file: 6,
            identity: IDENT,
            ..VersionState::default()
        };
        match ManifestWriter::create(&dynfs(&fs), dir(), 9, &snap) {
            Err(Error::InvalidArgument(_)) => {}
            r => panic!(
                "create with size {size}: expected InvalidArgument, got {:?}",
                r.map(|w| w.number())
            ),
        }
        assert!(
            fs.list(dir()).unwrap().is_empty(),
            "size {size}: create wrote"
        );
        let fs = new_fs();
        let base = VersionState {
            next_file: 6,
            identity: IDENT,
            ..VersionState::default()
        };
        let mut w = ManifestWriter::create(&dynfs(&fs), dir(), 9, &base).unwrap();
        let before = fs.read_all(&path(&manifest_name(9))).unwrap();
        let mut e = VersionEdit::new();
        e.add_table(0, t);
        match w.append(&e) {
            Err(Error::InvalidArgument(_)) => {}
            r => panic!("append with size {size}: expected InvalidArgument, got {r:?}"),
        }
        assert_eq!(
            fs.read_all(&path(&manifest_name(9))).unwrap(),
            before,
            "size {size}: append wrote"
        );
    }
}

/// An edit of the writer adds tables with tag 7 and never writes an
/// `Identity` or a tag 4.
#[test]
fn appended_edits_use_tag_7_only() {
    let fs = new_fs();
    let snap = VersionState {
        levels: vec![vec![table(5, 1, nonce_of(5))]],
        next_file: 0x10,
        last_seq: 5,
        identity: IDENT,
        ..VersionState::default()
    };
    let mut w = ManifestWriter::create(&dynfs(&fs), dir(), 9, &snap).unwrap();
    let mut e = VersionEdit::new();
    e.remove_table(0, 5)
        .add_table(1, table(5, 1, nonce_of(5)))
        .add_table(0, table(0x10, 4, nonce_of(0x10)))
        .next_file(0x11);
    w.append(&e).unwrap();
    let (_, _, b) = current_manifest(&fs);
    let m = parse_strict(&b).unwrap_or_else(|e| panic!("the writer's file: {e}"));
    assert_eq!(check_identity_placement(&m), Ok(IDENT));
    assert_eq!(
        m.records[1].tags,
        vec![
            Tag::Remove(0, 5),
            Tag::Add2(1, table(5, 1, nonce_of(5))),
            Tag::Add2(0, table(0x10, 4, nonce_of(0x10))),
            Tag::NextFile(0x11),
        ]
    );
}

/// The carried proof of `create_carrying` keeps each dead table's nonce:
/// `recover_with_dead` names it with its tag 7 fields.
#[test]
fn carried_proof_keeps_nonces() {
    let fs = new_fs();
    let snap = VersionState {
        levels: vec![vec![table(5, 1, nonce_of(5))]],
        next_file: 0x10,
        last_seq: 5,
        identity: IDENT,
        ..VersionState::default()
    };
    let mut dead = table(7, 2, 0xDEAD);
    dead.store_uuid = OTHER_UUID;
    dead.origin_shard = 3;
    ManifestWriter::create_carrying(&dynfs(&fs), dir(), 9, &snap, &[(2, dead.clone())]).unwrap();
    let (_, _, b) = current_manifest(&fs);
    let m = parse_strict(&b).unwrap();
    assert_eq!(check_identity_placement(&m), Ok(IDENT));
    assert_eq!(
        m.records[1].tags,
        vec![Tag::Add2(2, dead.clone()), Tag::Remove(2, 7)],
        "the carry record"
    );
    let (v, d) = recover_with_dead(&dynfs(&fs), dir()).unwrap();
    assert_eq!(d.get(&7), Some(&(2, dead)));
    assert_eq!(v.identity, IDENT);
}

// ---------------------------------------------------------------------------
// Writer rules

/// `NextFile` never decreases: an edit whose `NextFile` is below the
/// version's is `InvalidArgument` and writes nothing; an equal one is
/// valid.
#[test]
fn writer_refuses_a_falling_next_file() {
    let fs = new_fs();
    let snap = VersionState {
        next_file: 0x20,
        identity: IDENT,
        ..VersionState::default()
    };
    let mut w = ManifestWriter::create(&dynfs(&fs), dir(), 9, &snap).unwrap();
    let p = path(&manifest_name(9));
    let mut e = VersionEdit::new();
    e.next_file(0x20);
    w.append(&e).expect("an equal NextFile is valid");
    let len = fs.read_all(&p).unwrap().len();
    for bad in [0x1f, 0] {
        let mut e = VersionEdit::new();
        e.next_file(bad);
        match w.append(&e) {
            Err(Error::InvalidArgument(_)) => {}
            r => panic!("NextFile {bad:#x} after 0x20: expected InvalidArgument, got {r:?}"),
        }
        assert_eq!(fs.read_all(&p).unwrap().len(), len, "{bad:#x}: written");
    }
    let mut e = VersionEdit::new();
    e.next_file(0x21);
    w.append(&e).expect("the writer stays usable");
    assert_eq!(recover_fs(&fs).unwrap().next_file, 0x21);
}

// ---------------------------------------------------------------------------
// Accessors

/// `Identity::generate` is two `Fs::nonce` draws, the first in bytes 0..8,
/// each little-endian; shard and epoch 0.
#[test]
fn identity_generate_is_two_nonce_draws() {
    let fs = ScriptedNonceFs {
        inner: new_fs(),
        script: Mutex::new(vec![0x0807_0605_0403_0201, 0x100f_0e0d_0c0b_0a09]),
    };
    let id = Identity::generate(&fs);
    assert_eq!(
        id,
        Identity {
            store_uuid: [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            origin_shard: 0,
            writer_epoch: 0,
        }
    );
    assert!(
        fs.script.lock().unwrap().is_empty(),
        "generate takes exactly two draws"
    );
}

/// `VersionState::table_nonce` names each table's nonce, at any level, and
/// `None` for a number the version does not hold.
#[test]
fn table_nonce_accessor() {
    let v = golden_snapshot();
    assert_eq!(v.table_nonce(5), Some(0));
    assert_eq!(v.table_nonce(6), Some(u64::MAX));
    assert_eq!(v.table_nonce(7), Some(0x7777));
    assert_eq!(v.table_nonce(8), None);
    assert_eq!(VersionState::default().table_nonce(0), None);
}

/// `ManifestWriter::identity` is the identity it wrote, and stays so after
/// appends.
#[test]
fn writer_identity_accessor() {
    let fs = new_fs();
    let mut w = ManifestWriter::create(&dynfs(&fs), dir(), 0x31, &golden_snapshot()).unwrap();
    assert_eq!(w.identity(), golden_identity());
    let mut e = VersionEdit::new();
    e.log_number(5);
    w.append(&e).unwrap();
    assert_eq!(w.identity(), golden_identity());
}

// ---------------------------------------------------------------------------
// Corruption: errors, never panics

/// Recovery of `fs` returns, and does not panic.
fn recover_no_panic(
    fs: &gluon_storage::fs::SimFs,
    ctx: &str,
) -> gluon_storage::Result<VersionState> {
    catch_unwind(AssertUnwindSafe(|| recover_fs(fs)))
        .unwrap_or_else(|p| panic!("{ctx}: recovery panicked: {}", panic_text(&*p)))
}

/// The first tag byte of `payload` that no format version has used (above
/// 8, or 0), if the spec decoder reaches one before any other fault.
fn unknown_tag(payload: &[u8]) -> Option<u64> {
    let e = decode_payload(payload).err()?;
    let tag: u64 = e.strip_prefix("unknown tag ")?.parse().unwrap();
    assert_ne!(tag, 8, "fixture: the spec decoder does not know tag 8");
    Some(tag)
}

/// Tags 6 and 7 cut short at every length, with valid checksums, as the
/// snapshot's first tag and in a later record, mid-file and final. The cut
/// tag takes its missing bytes from the tags after it, and what is left of
/// those parses as further tags. Where that reaches a tag no version has
/// used, the record reads as a newer build's (`UnsupportedVersion`, slice
/// FMT-A); every other cut is `Corruption`.
#[test]
fn truncated_tags_6_and_7_are_corruption() {
    let ident = ident_bytes(&IDENT, 0);
    let add = payload(&[Tag::Add2(1, table(0x10, 1, 7))]);
    let base = vec![
        Tag::NextFile(0x20),
        Tag::LastSeq(5),
        Tag::Add2(0, table(5, 1, nonce_of(5))),
    ];
    let mut newer = Vec::new();
    for cut in 1..ident.len() {
        let mut snap = vec![Tag::Raw(ident[..cut].to_vec())];
        snap.extend(base.clone());
        let unknown = unknown_tag(&payload(&snap));
        let fs = build_store(9, &manifest(9, &[snap]).bytes);
        let r = recover_no_panic(&fs, &format!("Identity cut to {cut}"));
        let ok = match (unknown, &r) {
            (Some(tag), Err(Error::UnsupportedVersion { found, .. })) => *found == tag,
            (None, Err(Error::Corruption(_))) => true,
            _ => false,
        };
        assert!(ok, "Identity cut to {cut}, unknown tag {unknown:?}: {r:?}");
        if unknown.is_some() {
            newer.push(cut);
        }
    }
    // By hand: these cuts leave `Identity`'s reserved field 0 and the next
    // tag byte inside `NextFile`'s, `LastSeq`'s or the table number's value.
    let want: Vec<usize> = (7..=10).chain(16..=19).chain(25..=32).collect();
    assert_eq!(newer, want, "the Identity cuts that reach an unknown tag");
    for cut in 1..add.len() {
        // Nothing follows the cut tag in its record.
        assert_eq!(unknown_tag(&add[..cut]), None, "AddTable2 cut to {cut}");
        for last in [false, true] {
            let mut snap = vec![Tag::Ident(IDENT)];
            snap.extend(base.clone());
            let mut edits = vec![snap, vec![Tag::Raw(add[..cut].to_vec())]];
            if !last {
                edits.push(vec![Tag::LogNumber(1)]);
            }
            let fs = build_store(9, &manifest(9, &edits).bytes);
            let ctx = format!("AddTable2 cut to {cut}, final record: {last}");
            let r = recover_no_panic(&fs, &ctx);
            assert!(matches!(r, Err(Error::Corruption(_))), "{ctx}: {r:?}");
        }
    }
}

/// Malformed `AddTable2` key lengths, with valid checksums: past the end,
/// non-canonical, too long, `u64::MAX`.
#[test]
fn malformed_tag_7_keys_are_corruption() {
    let prefix = || {
        let mut p = vec![7, 0];
        put_u64(&mut p, 0x10);
        put_u32(&mut p, 1);
        put_u64(&mut p, 7);
        p.extend_from_slice(&IDENT.store_uuid);
        put_u32(&mut p, 0);
        p
    };
    let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut p = prefix();
    p.extend_from_slice(&[5, b'a', b'b']);
    cases.push(("smallest past the end", p));
    let mut p = prefix();
    p.extend_from_slice(&[0x80, 0x00]);
    cases.push(("non-canonical key length", p));
    let mut p = prefix();
    p.extend_from_slice(&[0xFF; 11]);
    cases.push(("key length varint too long", p));
    let mut p = prefix();
    put_varint(&mut p, u64::MAX);
    p.extend_from_slice(b"xyz");
    cases.push(("key length u64::MAX", p));
    for (what, p) in cases {
        for last in [false, true] {
            let mut edits = vec![
                vec![Tag::Ident(IDENT), Tag::NextFile(0x20), Tag::LastSeq(5)],
                vec![Tag::Raw(p.clone())],
            ];
            if !last {
                edits.push(vec![Tag::LogNumber(1)]);
            }
            let fs = build_store(9, &manifest(9, &edits).bytes);
            let ctx = format!("{what}, final record: {last}");
            let r = recover_no_panic(&fs, &ctx);
            assert!(matches!(r, Err(Error::Corruption(_))), "{ctx}: {r:?}");
        }
    }
}

/// A spec-built manifest with tags 6 and 7, truncated at every offset and
/// with every byte flipped: recovery returns (no panic); before the final
/// record the result is `Corruption`, and it is never a version with
/// another identity.
#[test]
fn every_cut_and_flip_of_a_tag_6_7_manifest_is_handled() {
    let mut edits = vec![snapshot_tags(&golden_snapshot())];
    edits.extend(golden_edits());
    let g = manifest(GOLDEN_NUMBER, &edits);
    let last_start = g.recs.last().unwrap().0;
    for len in 0..g.bytes.len() {
        let fs = build_store(GOLDEN_NUMBER, &g.bytes[..len]);
        if let Ok(v) = recover_no_panic(&fs, &format!("cut to {len}")) {
            assert_eq!(v.identity, golden_identity(), "cut to {len}");
        }
    }
    for at in 0..g.bytes.len() {
        for mask in [0x01u8, 0x80, 0xFF] {
            let mut b = g.bytes.clone();
            b[at] ^= mask;
            let fs = build_store(GOLDEN_NUMBER, &b);
            let ctx = format!("byte {at} ^ {mask:#04x}");
            let r = recover_no_panic(&fs, &ctx);
            if at < last_start {
                assert!(matches!(r, Err(Error::Corruption(_))), "{ctx}: {r:?}");
            } else if let Ok(v) = r {
                assert_eq!(v.identity, golden_identity(), "{ctx}");
            }
        }
    }
}

/// Recovery reads only: a refused manifest leaves the directory unchanged.
#[test]
fn recovery_of_a_hostile_manifest_writes_nothing() {
    let edits = vec![vec![Tag::Ident(IDENT), Tag::NextFile(2), Tag::Ident(IDENT)]];
    let fs = build_store(9, &manifest(9, &edits).bytes);
    let before = dir_image(&fs);
    let _ = recover_no_panic(&fs, "second Identity");
    assert!(dir_image(&fs) == before, "recovery changed the directory");
}

// ---------------------------------------------------------------------------
// Slice 049a §4.6: tag 8 (`AddTable3`, design 05 §2.4) golden bytes.
// ---------------------------------------------------------------------------

/// The tag 8 golden manifest's number.
const GOLDEN_TAG8_NUMBER: u64 = 0x51;
/// XXH3-64 (seed 0) of the tag 8 golden manifest file: the golden snapshot,
/// then one edit with a tag 7 record and tag 8 records with `bound_flags`
/// 0, 1 (entry-free) and 2. Pinned at the red commit from the spec encoder
/// (`tag8_spec_encoding` checks it without the writer).
const GOLDEN_TAG8_FILE_XXH3: u64 = 0xa6f7_7f99_1b36_ed75;

/// The tag 8 golden edit's tables, in edit order, with their levels: a
/// tag 7 table, then tag 8 tables with `bound_flags` 0 (`rd_covered` 0),
/// 1 (entry-free, `rd_covered` 1) and 2 (`rd_covered` `u64::MAX`).
fn tag8_golden_tables() -> Vec<(u8, TableMeta)> {
    let id = golden_identity();
    let mk = |n: u64, pages: u32| {
        let mut t = table(n, pages, nonce_of(n));
        t.store_uuid = id.store_uuid;
        t
    };
    let t40 = mk(0x40, 2);
    let mut t41 = mk(0x41, 4);
    t41.smallest = b"a".to_vec();
    t41.largest = b"p".to_vec();
    t41.min_seq = 101;
    t41.max_seq = 150;
    t41.entries = 40;
    t41.rd = Some(TableRd {
        bound_flags: 0,
        fragments: 2,
        min_seq: 120,
        max_seq: 160,
        covered: 0,
    });
    let mut t42 = mk(0x42, 2);
    t42.smallest = Vec::new();
    t42.largest = b"z".to_vec();
    t42.min_seq = 0;
    t42.max_seq = 0;
    t42.entries = 0;
    t42.rd = Some(TableRd {
        bound_flags: 1,
        fragments: 2,
        min_seq: 3,
        max_seq: 9,
        covered: 1,
    });
    let mut t43 = mk(0x43, 3);
    t43.smallest = vec![0xFF; 3];
    t43.largest = Vec::new();
    t43.min_seq = 170;
    t43.max_seq = 180;
    t43.entries = 7;
    t43.rd = Some(TableRd {
        bound_flags: 2,
        fragments: 1,
        min_seq: 190,
        max_seq: 190,
        covered: u64::MAX,
    });
    vec![(0, t40), (1, t41), (0, t42), (2, t43)]
}

/// The tag 8 golden edit as the spec encodes it.
fn tag8_golden_edit() -> Vec<Tag> {
    let mut e: Vec<Tag> = tag8_golden_tables()
        .into_iter()
        .map(|(l, m)| Tag::Raw(tag8::add_tag(l, &m)))
        .collect();
    e.push(Tag::NextFile(0x52));
    e.push(Tag::LastSeq(300));
    e
}

/// The tag 8 golden manifest, from the spec encoder.
fn tag8_golden_spec() -> Vec<u8> {
    let edits = vec![snapshot_tags(&golden_snapshot()), tag8_golden_edit()];
    manifest_with_nonce(GOLDEN_TAG8_NUMBER, GOLDEN_NONCE, &edits).bytes
}

/// Pins the spec encoding of the tag 8 golden data (no writer involved):
/// tag 8's layout field by field, tag 7 for the table without `rd`
/// (byte-identical to `payload`'s tag 7), and the file's XXH3.
#[test]
fn tag8_spec_encoding() {
    let tables = tag8_golden_tables();
    let (l, m) = &tables[1];
    let p = tag8::tag8(*l, m);
    let mut want = payload(&[Tag::Add2(*l, m.clone())]);
    want[0] = 8;
    want.push(0);
    want.extend_from_slice(&2u32.to_le_bytes());
    want.extend_from_slice(&120u64.to_le_bytes());
    want.extend_from_slice(&160u64.to_le_bytes());
    want.extend_from_slice(&0u64.to_le_bytes());
    assert_eq!(
        p, want,
        "tag 8 is tag 7's fields, then bound_flags and the four rd fields"
    );
    let (l, m) = &tables[0];
    assert_eq!(
        tag8::add_tag(*l, m),
        payload(&[Tag::Add2(*l, m.clone())]),
        "a table without rd is tag 7"
    );
    let h = xxh3(&tag8_golden_spec(), 0);
    assert_eq!(
        h, GOLDEN_TAG8_FILE_XXH3,
        "tag 8 golden fingerprint changed: {h:#018x}"
    );
}

/// Slice 049a §4.6 (`tag8_golden_bytes`): the writer, with the nonce
/// fixed, writes the golden snapshot and the tag 8 edit byte-equal to the
/// spec encoding, whose XXH3 is pinned; `recover` returns every record
/// equal, `rd` included.
#[test]
fn tag8_golden_bytes() {
    let fs = new_fs();
    let fixed = fixed_nonce(&fs, GOLDEN_NONCE);
    let mut w = ManifestWriter::create(&fixed, dir(), GOLDEN_TAG8_NUMBER, &golden_snapshot())
        .unwrap_or_else(|e| panic!("create: {e}"));
    let mut e = VersionEdit::new();
    for (l, m) in tag8_golden_tables() {
        e.add_table(l, m);
    }
    e.next_file(0x52);
    e.last_seq(300);
    w.append(&e)
        .unwrap_or_else(|err| panic!("append the tag 8 edit: {err}"));
    let file = fs
        .read_all(&path(&manifest_name(GOLDEN_TAG8_NUMBER)))
        .unwrap();
    assert!(
        file == tag8_golden_spec(),
        "the writer's file differs from the spec encoding of the tag 8 golden data"
    );
    assert_eq!(
        xxh3(&file, 0),
        GOLDEN_TAG8_FILE_XXH3,
        "tag 8 golden file fingerprint"
    );
    let (v, _) = recover_with_dead(&g3b_util::dynfs(&fs), dir())
        .unwrap_or_else(|e| panic!("recover the tag 8 golden: {e}"));
    let got = metas(&v);
    for (l, m) in tag8_golden_tables() {
        assert!(
            got.contains(&(usize::from(l), m.clone())),
            "table {:#x} at L{l} recovered equal (rd {:?})",
            m.number,
            m.rd
        );
    }
}
