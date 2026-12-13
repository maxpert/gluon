//! Slice 039 (G3b) acceptance 2, and the engine's identity: a roll (slice
//! 036) writes `Identity` first and keeps the uuid; recovery through a roll
//! keeps every table's nonce; a store's uuid and its tables' nonces come
//! from `Fs::nonce` and never change.
//!
//! - `ManifestWriter::roll` directly: the new manifest's record 0 starts
//!   with the same `Identity`, its tables carry their nonces, uuids and
//!   shards (one inherited from another store included), the carry record
//!   is tag 7, and `ManifestWriter::identity` holds across two rolls.
//! - The engine (`Background::Inline`, `max_manifest_bytes` = 64 KiB, keys
//!   of 1 KiB, so a roll every few dozen flushes), through a wrapper `Fs`
//!   that logs every nonce it hands out:
//!   - a new store's uuid is two of those draws (each half little-endian),
//!     shard 0, epoch 0; two stores on one file system differ;
//!   - every table's nonce is one of those draws, distinct per table, and
//!     its uuid and shard are the store's;
//!   - after every flush and compaction, across at least two rolls, the
//!     current manifest starts with the same `Identity`, holds no tag 4,
//!     and every table keeps the nonce it was first seen with;
//!   - a read-write reopen and a read-only open keep all of it.

mod g3b_util;

use std::collections::{BTreeMap, BTreeSet};

use gluon_storage::Db;
use gluon_storage::manifest::{
    Identity, ManifestWriter, VersionEdit, VersionState, recover, recover_with_dead,
};

use g3b_util::*;

// ---------------------------------------------------------------------------
// ManifestWriter::roll

fn start() -> VersionState {
    let mut inherited = table(7, 2, 0x77);
    inherited.store_uuid = OTHER_UUID;
    inherited.origin_shard = 4;
    VersionState {
        levels: vec![
            vec![table(3, 1, nonce_of(3)), table(2, 1, nonce_of(2))],
            vec![inherited],
        ],
        log_number: 1,
        next_file: 8,
        last_seq: 9,
        identity: IDENT,
    }
}

/// The current manifest of `fs` parses, starts with `id`, and its record 0
/// lists exactly the tables of `v` with their tag 7 fields.
fn check_rolled(fs: &gluon_storage::fs::SimFs, number: u64, id: Identity, v: &VersionState) {
    let (n, _, b) = current_manifest(fs);
    assert_eq!(n, number, "CURRENT names the rolled manifest");
    let m = parse_strict(&b).unwrap_or_else(|e| panic!("rolled manifest {n}: {e}"));
    assert_eq!(
        check_identity_placement(&m),
        Ok(id),
        "rolled manifest {n}: Identity first, once, and no tag 4"
    );
    let snap: BTreeMap<u64, (usize, _)> = m.records[0]
        .tags
        .iter()
        .filter_map(|t| match t {
            Tag::Add2(l, t) => Some((t.number, (usize::from(*l), t.clone()))),
            _ => None,
        })
        .collect();
    assert_eq!(
        snap,
        tables(v),
        "rolled manifest {n}: the snapshot's tables, nonces included"
    );
}

#[test]
fn roll_writes_identity_first_and_keeps_every_nonce() {
    let fs = new_fs();
    let afs = dynfs(&fs);
    let mut w = ManifestWriter::create(&afs, dir(), 1, &start()).unwrap();
    // A compaction: 2 and 3 out of L0, 8 into L1.
    let mut e = VersionEdit::new();
    e.remove_table(0, 2)
        .remove_table(0, 3)
        .add_table(1, table(8, 4, nonce_of(8)))
        .next_file(9)
        .last_seq(10);
    w.append(&e).unwrap();
    w.awaiting_deletion([(0, table(2, 1, nonce_of(2))), (0, table(3, 1, nonce_of(3)))]);
    w.tables_deleted(&[2]);
    let before = recover(&afs, dir()).unwrap();
    assert_eq!(before.identity, IDENT, "before the roll");

    w.roll(&afs, dir(), 9, 10, before.levels.clone()).unwrap();
    check_rolled(&fs, 9, IDENT, &before);
    let (_, _, b) = current_manifest(&fs);
    let m = parse_strict(&b).unwrap();
    assert_eq!(
        m.records.get(1).map(|r| r.tags.clone()),
        Some(vec![
            Tag::Add2(0, table(3, 1, nonce_of(3))),
            Tag::Remove(0, 3)
        ]),
        "the carry record, tag 7 with the dead table's nonce"
    );
    let (after, dead) = recover_with_dead(&afs, dir()).unwrap();
    assert_eq!(after.identity, IDENT);
    assert_eq!(tables(&after), tables(&before));
    assert_eq!(dead.get(&3), Some(&(0, table(3, 1, nonce_of(3)))));
    assert_eq!(w.identity(), IDENT);

    // An edit, then a second roll: still the same identity and nonces.
    let mut e = VersionEdit::new();
    e.add_table(0, table(10, 1, nonce_of(10))).next_file(11);
    w.append(&e).unwrap();
    let before = recover(&afs, dir()).unwrap();
    w.roll(&afs, dir(), 11, 12, before.levels.clone()).unwrap();
    check_rolled(&fs, 11, IDENT, &before);
    let after = recover(&afs, dir()).unwrap();
    assert_eq!(after.identity, IDENT);
    assert_eq!(tables(&after), tables(&before));
    assert_eq!(w.identity(), IDENT);
}

/// The identity a roll writes is the manifest's own, whatever it is: one
/// with a non-zero shard and epoch round trips through two rolls.
#[test]
fn roll_copies_shard_and_epoch() {
    let id = Identity {
        store_uuid: [0x5A; 16],
        origin_shard: 3,
        writer_epoch: 7,
    };
    let fs = new_fs();
    let afs = dynfs(&fs);
    let mut s = start();
    s.identity = id;
    let mut w = ManifestWriter::create(&afs, dir(), 1, &s).unwrap();
    for n in [9u64, 10] {
        let v = recover(&afs, dir()).unwrap();
        w.roll(&afs, dir(), n, n + 1, v.levels.clone()).unwrap();
        check_rolled(&fs, n, id, &v);
        assert_eq!(recover(&afs, dir()).unwrap().identity, id);
    }
}

// ---------------------------------------------------------------------------
// The engine

/// Every table of `v`: its uuid and shard are the store's, its nonce was
/// handed out by the file system, and it equals the one first `seen`.
fn check_tables(
    v: &VersionState,
    id: &Identity,
    drawn: &BTreeSet<u64>,
    seen: &mut BTreeMap<u64, Origin>,
    ctx: &str,
) {
    for (n, (_, m)) in tables(v) {
        assert_eq!(
            (m.store_uuid, m.origin_shard),
            (id.store_uuid, id.origin_shard),
            "{ctx}: table {n}'s uuid and shard are not the store's"
        );
        assert!(
            drawn.contains(&m.nonce),
            "{ctx}: table {n}'s nonce {:#x} is no Fs::nonce draw",
            m.nonce
        );
        let first = *seen.entry(n).or_insert_with(|| origin(&m));
        assert_eq!(
            first,
            origin(&m),
            "{ctx}: table {n}'s nonce or origin changed"
        );
    }
}

/// The current manifest starts with `id`, once, and holds no tag 4.
fn check_current(fs: &gluon_storage::fs::SimFs, id: &Identity, ctx: &str) -> u64 {
    let (n, _, b) = current_manifest(fs);
    let m = parse_strict(&b).unwrap_or_else(|e| panic!("{ctx}: manifest {n}: {e}"));
    let got = check_identity_placement(&m).unwrap_or_else(|e| panic!("{ctx}: manifest {n}: {e}"));
    assert_eq!(&got, id, "{ctx}: manifest {n}'s identity");
    n
}

/// A new store's identity: two nonce draws, shard 0, epoch 0.
fn check_new_identity(id: &Identity, drawn: &BTreeSet<u64>, ctx: &str) {
    let (a, b) = uuid_halves(&id.store_uuid);
    assert!(
        drawn.contains(&a) && drawn.contains(&b),
        "{ctx}: store_uuid {:02x?} is not two Fs::nonce draws (each half little-endian)",
        id.store_uuid
    );
    assert_ne!(a, b, "{ctx}: the two halves are one draw");
    assert_eq!(
        (id.origin_shard, id.writer_epoch),
        (0, 0),
        "{ctx}: shard and epoch"
    );
}

#[test]
fn new_store_identity_comes_from_nonce_draws() {
    let fs = new_fs();
    let log = NonceLog::default();
    let mut ids = Vec::new();
    for d in ["/db", "/db2"] {
        let db = Db::open(NonceFs::over(&fs, &log), std::path::Path::new(d), opts())
            .unwrap_or_else(|e| panic!("open {d}: {e}"));
        db.close().unwrap();
        let v = recover(&dynfs(&fs), std::path::Path::new(d)).unwrap();
        let drawn: BTreeSet<u64> = logged(&log).into_iter().collect();
        check_new_identity(&v.identity, &drawn, d);
        ids.push(v.identity);
    }
    assert_ne!(
        ids[0].store_uuid, ids[1].store_uuid,
        "two stores on one file system got the same uuid"
    );
}

#[test]
fn engine_rolls_keep_identity_and_nonces() {
    let fs = new_fs();
    let log = NonceLog::default();
    let db = Db::open(NonceFs::over(&fs, &log), dir(), opts()).unwrap();
    let id = recover_fs(&fs).unwrap().identity;
    check_new_identity(&id, &logged(&log).into_iter().collect(), "new store");
    let mut seen: BTreeMap<u64, Origin> = BTreeMap::new();
    let mut manifests = BTreeSet::new();
    manifests.insert(check_current(&fs, &id, "after open"));
    let mut i = 0u64;
    while manifests.len() < 3 {
        assert!(i < 600, "fixture: fewer than two rolls after {i} flushes");
        db.put(&key(i, 1000), &i.to_le_bytes()).unwrap();
        db.flush().unwrap();
        if i % 7 == 6 {
            db.compact_all().unwrap();
        }
        let ctx = format!("after write {i}");
        let v = recover_fs(&fs).unwrap_or_else(|e| panic!("{ctx}: recover: {e}"));
        assert_eq!(v.identity, id, "{ctx}: identity");
        let drawn: BTreeSet<u64> = logged(&log).into_iter().collect();
        check_tables(&v, &id, &drawn, &mut seen, &ctx);
        manifests.insert(check_current(&fs, &id, &ctx));
        i += 1;
    }
    db.close().unwrap();
    // Distinct nonces: one file system, no crash, so every draw differs.
    let nonces: BTreeSet<u64> = seen.values().map(|o| o.0).collect();
    assert_eq!(
        nonces.len(),
        seen.len(),
        "two tables share a nonce: {seen:x?}"
    );

    // A read-write reopen and a read-only open keep the identity and every
    // table's nonce.
    for ro in [false, true] {
        let o = if ro { read_only(opts()) } else { opts() };
        let db = Db::open(NonceFs::over(&fs, &log), dir(), o)
            .unwrap_or_else(|e| panic!("reopen (read-only: {ro}): {e}"));
        let ctx = format!("reopened, read-only: {ro}");
        let v = recover_fs(&fs).unwrap();
        assert_eq!(v.identity, id, "{ctx}: identity");
        let drawn: BTreeSet<u64> = logged(&log).into_iter().collect();
        check_tables(&v, &id, &drawn, &mut seen, &ctx);
        check_current(&fs, &id, &ctx);
        db.close().unwrap();
    }
}
