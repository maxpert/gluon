//! A repair refuses what it cannot decide, and writes compressed tables.
//!
//! - **Undecided store keys:** two stores' keys with equal counts and no
//!   table: refused, nothing changed, both keys named. A footer that fails to
//!   read fails a repair that takes the tables from their footers. (With a
//!   manifest it does not: see `repair_review1_moves.rs`.)
//! - **Another store's manifest:** `rebuild_manifest` over it: refused,
//!   nothing changed.
//! - **Codec and layout:** the outputs have the codec and the layout of
//!   `RepairOptions::open`, and the encoder's memory is reserved.
//! - **Mixed-up WAL segments:** this store's records under another key's
//!   header, a segment that fails to read while repair counts the store keys,
//!   another store's segment synced before the commit. (The same for an open
//!   is in `rpr2_store.rs`.)
//!
//! The repairs that must go on working are in `wal_store_key.rs` (a log
//! alone, a tie that a table decides, a rebuild that keeps the manifest's
//! UUID) and `unsupported_version.rs` (a majority without a table).
//!
//! Every `SimFs` draws the same nonces, so each store here burns a
//! different number of them first ([`store`]).

mod audit_util;
mod bg_util;
mod cc_util;
mod cd_util;
mod ce_util;
mod verify_util;

use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use audit_util::{
    WAL_HEADER_LEN, WAL_RECORD_HEADER_LEN, tree, wal_records, wal_rekey, wal_store_key,
};
use bg_util::{Ev, HookFs};
use gluon_storage::budget::{background_reserve, repair_encode_term, reserve_terms};
use gluon_storage::compress::{Codec, WriteMode};
use gluon_storage::db::ValueLayout;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimOp, SimRng};
use gluon_storage::repair::{RepairOptions, RepairReport, repair};
use gluon_storage::{Db, Error, Options, WriteBatch};
use verify_util::{arc, dir, fill, image, live_segments, rewrite, sim_tables, state};

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

// ───────────────────────────── stores ─────────────────────────────

/// A closed store whose UUID starts with the nonce number `burn`: with
/// `table`, five entries in a table; then four in the only log segment.
fn store(burn: u64, table: bool) -> (SimFs, Pairs) {
    let fs = SimFs::new();
    for _ in 0..burn {
        fs.nonce();
    }
    let db = verify_util::open(&fs, verify_util::opts()).expect("create");
    let mut all = Pairs::new();
    let mut put = |n: usize| {
        for _ in 0..n {
            let i = all.len();
            let (k, v) = (format!("s{burn}-{i:02}"), format!("value {i}"));
            let mut b = WriteBatch::new();
            b.put(k.as_bytes(), v.as_bytes());
            db.write(&b, true).expect("write");
            all.push((k.into_bytes(), v.into_bytes()));
        }
    };
    if table {
        put(5);
        db.flush().expect("flush");
    }
    put(4);
    db.close().expect("close");
    assert_eq!(sim_tables(&fs).len(), usize::from(table), "fixture: tables");
    assert_eq!(live_segments(&arc(&fs), dir()).len(), 1, "fixture: log");
    (fs, all)
}

fn uuid(fs: &SimFs) -> [u8; 16] {
    state(&arc(fs), dir()).identity.store_uuid
}

/// The only live segment.
fn segment(fs: &SimFs) -> (PathBuf, Vec<u8>) {
    let (name, b) = live_segments(&arc(fs), dir()).swap_remove(0);
    (dir().join("wal").join(name), b)
}

/// A segment of the store [`store`]`(3, false)` as it would lie in `fs`'s
/// `wal/`, numbered above every file there, and that store's key.
fn others_segment(fs: &SimFs) -> (PathBuf, Vec<u8>, u64) {
    let (other, _) = store(3, false);
    let key = wal_store_key(&uuid(&other));
    assert_ne!(key, wal_store_key(&uuid(fs)), "fixture: one key");
    let n = state(&arc(fs), dir()).next_file + 10;
    let path = dir().join("wal").join(format!("{n:016x}.log"));
    let mut b = segment(&other).1;
    b[0x10..0x18].copy_from_slice(&n.to_le_bytes());
    wal_rekey(&path, &mut b, key);
    (path, b, key)
}

fn plant(fs: &SimFs, path: &Path, b: &[u8]) {
    let mut f = fs.create(path).expect("create");
    f.append(b).expect("append");
    f.sync().expect("sync");
    drop(f);
    fs.sync_dir(path.parent().unwrap()).expect("sync_dir");
}

/// Removes `CURRENT` and every manifest.
fn lose_manifest(fs: &SimFs) {
    for n in fs.list(dir()).expect("list") {
        if n == "CURRENT" || n.starts_with("MANIFEST-") {
            fs.remove(&dir().join(n)).expect("remove");
        }
    }
    fs.sync_dir(dir()).expect("sync_dir");
}

fn repair_opts(rebuild: bool, dry_run: bool) -> RepairOptions {
    let mut o = RepairOptions::new(verify_util::opts());
    o.rebuild_manifest = rebuild;
    o.dry_run = dry_run;
    o
}

fn repaired(fs: &SimFs, rebuild: bool, what: &str) -> RepairReport {
    repair(arc(fs), dir(), &repair_opts(rebuild, false))
        .unwrap_or_else(|e| panic!("{what}: repair: {e}"))
}

#[track_caller]
fn holds(fs: &SimFs, want: &[(Vec<u8>, Vec<u8>)], what: &str) {
    let db = verify_util::open(fs, verify_util::opts());
    let db = db.unwrap_or_else(|e| panic!("{what}: open: {e}"));
    let got = db.scan(b"", None, usize::MAX).expect("scan");
    assert!(
        got == want,
        "{what}: holds {} entries, want {}",
        got.len(),
        want.len()
    );
}

/// A repair of `fs`, dry or not, is an error that says what is wrong with
/// the files, and changes nothing. Returns its text.
#[track_caller]
fn refused(fs: &SimFs, rebuild: bool, what: &str) -> String {
    let before = image(fs, dir());
    let mut text = String::new();
    for dry_run in [true, false] {
        let what = format!("{what}, rebuild_manifest {rebuild}, dry_run {dry_run}");
        match repair(arc(fs), dir(), &repair_opts(rebuild, dry_run)) {
            Err(e @ (Error::InvalidArgument(_) | Error::Corruption(_))) => text = e.to_string(),
            Err(e) => panic!("{what}: {e:?}"),
            Ok(r) => panic!("{what}: not refused: {}", r.to_json()),
        }
        assert!(image(fs, dir()) == before, "{what}: the directory changed");
    }
    text
}

// ───────────────────────────── undecided store keys ─────────────────────────────

/// Whether `text` names the store key `key`: in hex, as a number or as the
/// bytes on disk (any of them will do).
fn names_key(text: &str, key: u64) -> bool {
    let text = text.to_lowercase();
    [key, key.swap_bytes()]
        .iter()
        .any(|k| text.contains(&format!("{k:016x}")))
}

/// One segment of each store: with records, and with headers only naming
/// the stores (this one's only record is damaged). With the other one moved
/// away, the repair recovers the log.
#[test]
fn a_tie_without_a_table_is_refused() {
    for records in [true, false] {
        let what = format!("segments with records: {records}");
        let (fs, all) = store(1, false);
        let own = wal_store_key(&uuid(&fs));
        let (stray, mut theirs, key) = others_segment(&fs);
        if !records {
            let (path, mut b) = segment(&fs);
            b.truncate(wal_records(&b)[0].1);
            // In the record's body: a damaged link leaves a record that
            // still names its store.
            b[WAL_HEADER_LEN + WAL_RECORD_HEADER_LEN] ^= 1;
            rewrite(&fs, &path, &b);
            theirs.truncate(WAL_HEADER_LEN);
        }
        plant(&fs, &stray, &theirs);
        lose_manifest(&fs);

        for rebuild in [false, true] {
            let text = refused(&fs, rebuild, &what);
            for k in [own, key] {
                assert!(names_key(&text, k), "{what}: key {k:016x} not in: {text}");
            }
            assert!(text.contains("move"), "{what}: no way out in: {text}");
        }
        fs.remove(&stray).expect("remove");
        repaired(&fs, false, &what);
        assert_eq!(wal_store_key(&uuid(&fs)), own, "{what}: the key");
        holds(&fs, if records { &all } else { &[] }, &what);
    }
}

/// One table of each store: as many files, and as many tables.
#[test]
fn a_tie_with_equally_many_tables_is_refused() {
    let what = "one table each";
    let (fs, all) = store(1, true);
    let (other, _) = store(3, true);
    let (own, key) = (wal_store_key(&uuid(&fs)), wal_store_key(&uuid(&other)));
    assert_ne!(own, key, "fixture: one key");
    let theirs = sim_tables(&other).swap_remove(0).path;
    let n = state(&arc(&fs), dir()).next_file + 10;
    let stray = dir().join(format!("{n:016x}.gtb"));
    plant(&fs, &stray, &other.read_all(&theirs).expect("read"));
    // Its segment too, as the first store has one.
    let (segment, b, _) = others_segment(&fs);
    plant(&fs, &segment, &b);
    lose_manifest(&fs);

    for rebuild in [false, true] {
        let text = refused(&fs, rebuild, what);
        for k in [own, key] {
            assert!(names_key(&text, k), "{what}: key {k:016x} not in: {text}");
        }
        assert!(text.contains("move"), "{what}: no way out in: {text}");
    }
    fs.remove(&stray).expect("remove");
    repaired(&fs, false, what);
    assert_eq!(wal_store_key(&uuid(&fs)), own, "{what}: the key");
    holds(&fs, &all, what);
}

/// `path`'s first `op` in a repair fails: so does the repair, and nothing
/// changes. The next one recovers `all`.
#[track_caller]
fn fails_the_repair(fs: &SimFs, op: SimOp, path: &Path, rebuild: bool, all: &Pairs) {
    let what = format!(
        "{op:?} of {} fails, rebuild_manifest {rebuild}",
        path.display()
    );
    let before = image(fs, dir());
    let p = path.to_path_buf();
    fs.fail_next(op, move |x| x == p, ErrorKind::Other, 1);
    let r = repair(arc(fs), dir(), &repair_opts(rebuild, false));
    assert_eq!(fs.faults_fired(), 1, "{what}: fixture: the fault");
    match r {
        Err(Error::Io(_)) => {}
        Err(e) => panic!("{what}: {e:?}"),
        Ok(r) => panic!("{what}: repaired: {}", r.to_json()),
    }
    assert!(image(fs, dir()) == before, "{what}: the directory changed");
    assert!(!repaired(fs, rebuild, &what).lost(), "{what}: then");
    holds(fs, all, &what);
}

/// Both when the vote needs the footer and when the manifest that reads
/// says whose store it is: either way the table would be left out as one
/// without an identity.
#[test]
fn a_footer_that_fails_to_read_fails_the_repair() {
    for rebuild in [false, true] {
        let (fs, all) = store(1, true);
        let table = sim_tables(&fs).swap_remove(0).path;
        if !rebuild {
            lose_manifest(&fs);
        }
        fails_the_repair(&fs, SimOp::Read, &table, rebuild, &all);
    }
}

/// The read fails while repair counts the store keys.
#[test]
fn a_segment_that_fails_to_read_fails_the_repair() {
    for op in [SimOp::Open, SimOp::Read] {
        let (fs, all) = store(1, true);
        let path = segment(&fs).0;
        lose_manifest(&fs);
        fails_the_repair(&fs, op, &path, false, &all);
    }
}

// ───────────────────────────── another store's manifest ─────────────────────────────

/// Without the other store's manifest, the same repair recovers everything.
#[test]
fn a_rebuild_over_another_stores_manifest_is_refused() {
    let (other, _) = store(3, false);
    for table in [false, true] {
        let what = format!("a store with a table: {table}");
        let (fs, all) = store(1, table);
        let own = uuid(&fs);
        lose_manifest(&fs);
        for n in other.list(dir()).expect("list") {
            if n == "CURRENT" || n.starts_with("MANIFEST-") {
                let p = dir().join(n);
                plant(&fs, &p, &other.read_all(&p).expect("read"));
            }
        }
        assert_eq!(uuid(&fs), uuid(&other), "fixture: the manifest");
        refused(&fs, true, &what);

        lose_manifest(&fs);
        repaired(&fs, true, &what);
        assert_eq!(uuid(&fs)[..8], own[..8], "{what}: the key");
        holds(&fs, &all, &what);
    }
}

// ───────────────────────────── mixed-up WAL segments ─────────────────────────────

/// A segment whose header names another store, over records of this one, is
/// this store's, damaged: lost, counted and kept in `lost/`, never reported
/// as another's. So is one with no header, which names no store at all: no
/// file of another store is there, so no rebuild is refused.
#[test]
fn a_destroyed_header_is_not_another_store() {
    let other = wal_store_key(&uuid(&store(3, false).0));
    for (header, table) in [
        ("another key's", false),
        ("another key's", true),
        ("zeroed", false),
        ("zeroed", true),
    ] {
        for how in ["manifest", "rebuild", "no manifest"] {
            if how == "no manifest" && !table {
                continue; // Nothing says whose store it is.
            }
            let what = format!("header {header}, table {table}, {how}");
            let (fs, all) = store(1, table);
            let own = uuid(&fs);
            let (path, clean) = segment(&fs);
            let mut b = clean.clone();
            if header == "zeroed" {
                b[..WAL_HEADER_LEN].fill(0);
            } else {
                wal_rekey(&path, &mut b, other);
                b[WAL_HEADER_LEN..].copy_from_slice(&clean[WAL_HEADER_LEN..]);
            }
            rewrite(&fs, &path, &b);
            if how == "no manifest" {
                lose_manifest(&fs);
            }
            let r = repaired(&fs, how == "rebuild", &what);
            assert!(r.left_out.is_empty(), "{what}: {}", r.to_json());
            assert_eq!(r.wal.bytes_lost, b.len() as u64, "{what}: bytes lost");
            let lost = tree(&fs, &dir().join("lost"));
            assert!(lost.values().any(|x| *x == b), "{what}: not in lost/");
            assert_eq!(uuid(&fs), own, "{what}: the UUID");
            holds(&fs, if table { &all[..5] } else { &[] }, &what);
        }
    }
}

/// A repair moves another store's segment after the commit, when nothing
/// can fail any more: its bytes are durable before it, also if whoever put
/// the file there never synced it.
#[test]
fn another_stores_segment_is_synced_before_the_commit() {
    for rebuild in [false, true] {
        let what = format!("rebuild_manifest {rebuild}");
        let (fs, all) = store(1, true);
        let (path, b, _) = others_segment(&fs);
        let mut f = fs.create(&path).expect("create");
        f.append(&b).expect("append");
        f.flush().expect("flush");
        drop(f);
        let len = b.len() as u64;
        assert_ne!(fs.synced_len(&path), Some(len), "fixture: synced");

        let hook = HookFs::over(&fs);
        let at_commit = Arc::new(Mutex::new(Vec::new()));
        let (sim, seen) = (fs.clone(), Arc::clone(&at_commit));
        hook.set_hook(move |e| {
            if let Ev::Rename(_, to) = e
                && *to == dir().join("CURRENT")
            {
                seen.lock().unwrap().push(sim.synced_len(&path));
            }
            Ok(())
        });
        let r = repair(hook, dir(), &repair_opts(rebuild, false));
        let r = r.unwrap_or_else(|e| panic!("{what}: repair: {e}"));
        assert_eq!(r.left_out.len(), 1, "{what}: {}", r.to_json());
        let at_commit = at_commit.lock().unwrap();
        assert_eq!(*at_commit, [Some(len)], "{what}: synced at the commit");
        holds(&fs, &all, &what);
    }
}

// ───────────────────────────── codec and layout ─────────────────────────────

fn codecs(layout: ValueLayout, codec: Codec, bottommost: Option<Codec>) -> Options {
    let mut o = ce_util::opts(layout, codec);
    o.compression.bottommost_codec = bottommost;
    o
}

/// The options decide, not the tables found, and of the two codecs the
/// bottommost one: nothing is below a repair's output. Values from an old
/// table, a newer one and the log; under 256 KiB of them, so without a
/// dictionary.
#[test]
fn a_repair_writes_with_the_codec_and_layout_of_its_options() {
    use Codec::{None as Raw, Simdlz};
    for layout in ce_util::layouts() {
        for (written, with, packed) in [
            ((Simdlz, None), (Simdlz, None), true),
            ((Raw, None), (Simdlz, None), true),
            ((Raw, None), (Raw, Some(Simdlz)), true),
            ((Simdlz, None), (Simdlz, Some(Raw)), false),
        ] {
            for rebuild in [false, true] {
                let what = format!(
                    "{}: written {written:?}, repaired {with:?}, rebuild_manifest {rebuild}",
                    ce_util::lname(layout)
                );
                let o = codecs(layout, with.0, with.1);
                let (fs, want) = three_places(&codecs(layout, written.0, written.1), &what);
                let mut ro = RepairOptions::new(o.clone());
                ro.rebuild_manifest = rebuild;
                let r = repair(arc(&fs), dir(), &ro);
                let r = r.unwrap_or_else(|e| panic!("{what}: repair: {e}"));
                assert!(!r.lost(), "{what}: {}", r.to_json());

                let ts = ce_util::tables(&fs);
                assert!(!ts.is_empty(), "{what}: no table");
                for t in &ts {
                    let f = &t.footer;
                    let ilv = layout != ValueLayout::Runs;
                    assert_eq!(f.ilv_map_pages > 0, ilv, "{what}: {}: the layout", t.name);
                    assert_eq!(u32::from(f.inline_max), ce_util::C, "{what}: {}", t.name);
                    for e in ce_util::entries(&arc(&fs), t, &what) {
                        let v = ce_util::value_of(t, &e, &what).expect("a value");
                        let k = cc_util::show(&e.key);
                        assert!(want.get(&e.key) == Some(&v), "{what}: {k}: its value");
                        let pack = packed && v.len() > ce_util::MIN;
                        assert_eq!(e.packed(), pack, "{what}: {k}: {} B packed", v.len());
                    }
                }
                let db = ce_util::open(&fs, &o, &what);
                let all: Pairs = want.into_iter().collect();
                assert!(cd_util::scan_all(&db).unwrap() == all, "{what}: the scan");
                let v = verify_util::verify(&db);
                assert!(v.is_clean(), "{what}: {}", verify_util::show(&v));
            }
        }
    }
}

/// A closed store under `o` with values below L0, newer ones in L0 and the
/// newest in the log, and what it holds.
fn three_places(o: &Options, what: &str) -> (SimFs, BTreeMap<Vec<u8>, Vec<u8>>) {
    let fs = SimFs::new();
    let db = ce_util::open(&fs, o, what);
    let mut r = SimRng::new(0x0072_7032);
    let mut want = BTreeMap::new();
    for step in 1..=3 {
        let pairs: Pairs = (0..120)
            .step_by(step)
            .map(|i| {
                let len = if i % 5 == 0 { 40 } else { 600 + i as usize * 8 };
                (ce_util::key(i), ce_util::text(&mut r, len))
            })
            .collect();
        ce_util::put_all(&db, &pairs, what);
        want.extend(pairs);
        match step {
            1 => db.compact_all().expect("compact_all"),
            2 => db.flush().expect("flush"),
            _ => {}
        }
    }
    db.close().expect("close");
    (fs, want)
}

/// Repair's merge holds the memory of one encoder, at least the one without
/// dictionaries. Cursors that fit the background share, but not beside that
/// smaller encoder, are `OverBudget` before anything is written. The same
/// store repairs with a larger share. (Cursors that fit beside the smaller
/// encoder only are repaired without dictionaries: `memory_budget_reserve.rs`.)
#[test]
fn the_encoder_is_reserved_in_the_repairs_budget() {
    // At least 64 value pages in a table: a cursor holds a whole group, 65
    // pages.
    const WINDOW: u64 = 65 * 4096;
    let runs = ValueLayout::Runs;
    let small = |mut o: Options| {
        o.table_bytes = 1 << 20;
        o.l0_compaction_trigger = 2;
        o.l0_stop_trigger = 4;
        o.compression.threads = 1;
        o
    };
    let o = small(ce_util::on(runs));
    let share = background_reserve(&o);
    let term = reserve_terms(&o).0 - reserve_terms(&small(ce_util::off(runs))).0;
    assert!(term > 8 * WINDOW, "fixture: an encode term of {term} B");
    let encoder = repair_encode_term(&o, WriteMode::NoDictionary);
    let n = (share - encoder / 2) / WINDOW;
    let cursors = n * WINDOW;
    assert!(
        cursors <= share && cursors + encoder > share,
        "fixture: {n} cursors, {cursors} B, an encoder of {encoder} B, a share of {share} B"
    );

    let fs = SimFs::new();
    let mut build = ce_util::off(runs);
    build.l0_compaction_trigger = 256;
    build.l0_stop_trigger = 512;
    let db = ce_util::open(&fs, &build, "fixture");
    for t in 0..n {
        let mut b = WriteBatch::new();
        for j in 0..5 {
            let i = j * n + t;
            b.put(&ce_util::key(i), &fill(i, 60_000));
        }
        db.write(&b, true).expect("write");
        db.flush().expect("flush");
    }
    db.close().expect("close");
    let ts = sim_tables(&fs);
    let whole = |t: &verify_util::TableInfo| {
        t.level == 0 && t.footer.group_pages - t.footer.key_pages >= 64
    };
    assert!(
        ts.len() as u64 == n && ts.iter().all(whole),
        "fixture: tables"
    );

    let what = format!("{n} cursors, {cursors} B, a share of {share} B, an encoder of {encoder} B");
    let before = image(&fs, dir());
    match repair(arc(&fs), dir(), &RepairOptions::new(o.clone())) {
        Err(Error::OverBudget(_)) => {}
        Err(e) => panic!("{what}: {e:?}"),
        Ok(_) => panic!("{what}: repaired"),
    }
    assert!(image(&fs, dir()) == before, "{what}: the store changed");

    let mut larger = o;
    larger.table_bytes = 128 << 20;
    let share = background_reserve(&larger);
    assert!(share > cursors + 2 * term, "fixture: {share} B");
    let r = repair(arc(&fs), dir(), &RepairOptions::new(larger.clone()));
    let r = r.unwrap_or_else(|e| panic!("{what}: with {share} B: {e}"));
    assert!(!r.lost(), "{what}: {}", r.to_json());
    let db = Db::open(arc(&fs), dir(), larger).expect("open");
    for i in 0..5 * n {
        let v = db.get(&ce_util::key(i)).expect("get");
        assert!(v == Some(fill(i, 60_000)), "{what}: key {i}");
    }
}

// ───────────────────────────── more mixed-up stores ─────────────────────────────

/// Replaces `fs`'s `CURRENT` and manifests by `other`'s.
fn take_manifest(fs: &SimFs, other: &SimFs) {
    lose_manifest(fs);
    for n in other.list(dir()).expect("list") {
        if n == "CURRENT" || n.starts_with("MANIFEST-") {
            let p = dir().join(n);
            plant(fs, &p, &other.read_all(&p).expect("read"));
        }
    }
    assert_eq!(uuid(fs), uuid(other), "fixture: the manifest");
}

/// Without `rebuild_manifest` too: the repair would leave an empty store and
/// say that nothing was lost. Also when that manifest lists a table under a
/// number this store uses.
#[test]
fn a_repair_with_another_stores_manifest_is_refused() {
    for (table, listed) in [(false, false), (true, false), (true, true)] {
        let what = format!("a store with a table: {table}, one listed: {listed}");
        let (fs, all) = store(1, table);
        let (other, _) = store(3, listed);
        let own = uuid(&fs);
        if listed {
            let name = |fs: &SimFs| sim_tables(fs).swap_remove(0).name;
            assert_eq!(name(&fs), name(&other), "fixture: one number");
        }
        take_manifest(&fs, &other);
        let text = refused(&fs, false, &what);
        for id in [own, uuid(&other)] {
            let key = wal_store_key(&id);
            assert!(names_key(&text, key), "{what}: {key:016x} not in: {text}");
        }
        assert!(text.contains("move"), "{what}: no way out in: {text}");

        lose_manifest(&fs);
        repaired(&fs, false, &what);
        assert_eq!(uuid(&fs)[..8], own[..8], "{what}: the key");
        holds(&fs, &all, &what);
    }
}

/// A store that never held an entry has a segment that is only a header: it
/// names the store, so a stray segment beside it stops no repair.
#[test]
fn an_empty_store_beside_another_stores_segment_is_repaired() {
    for rebuild in [false, true] {
        let what = format!("rebuild_manifest {rebuild}");
        let fs = SimFs::new();
        fs.nonce();
        let db = verify_util::open(&fs, verify_util::opts()).expect("create");
        db.close().expect("close");
        assert_eq!(segment(&fs).1.len(), WAL_HEADER_LEN, "fixture: the log");
        let own = uuid(&fs);
        let (path, b, _) = others_segment(&fs);
        plant(&fs, &path, &b);
        let r = repaired(&fs, rebuild, &what);
        assert!(!r.lost(), "{what}: {}", r.to_json());
        assert_eq!(uuid(&fs), own, "{what}: the UUID");
        holds(&fs, &[], &what);
    }
}

/// The last page of the only table: its path and offset.
fn footer_page(fs: &SimFs) -> (PathBuf, u64) {
    let t = sim_tables(fs).swap_remove(0);
    (t.path.clone(), u64::from(t.pages() - 1) * 4096)
}

/// All that would name a store is damaged, and a segment of another store is
/// there. The manifest lists the table, so the repair goes on and salvages
/// it. With `rebuild_manifest` that is refused, and the text leads to the
/// repair that works, not only to moving the manifest away.
#[test]
fn a_store_with_every_file_damaged_is_repaired_by_its_manifest() {
    let (base, all) = store(1, true);
    let own = uuid(&base);
    let (path, mut log) = segment(&base);
    log.fill(0);
    rewrite(&base, &path, &log);
    let (stray, b, _) = others_segment(&base);
    plant(&base, &stray, &b);
    let (table, at) = footer_page(&base);

    let fs = base.fork();
    let mut t = fs.read_all(&table).expect("read");
    t[at as usize + 100] ^= 1;
    rewrite(&fs, &table, &t);
    let what = "a damaged footer";
    let text = refused(&fs, true, what);
    assert!(text.contains("without --rebuild-manifest"), "{text}");
    assert!(text.contains("1 table "), "the damaged table: {text}");
    let r = repaired(&fs, false, what);
    assert!(r.lost(), "{what}: the log: {}", r.to_json());
    assert_eq!(uuid(&fs), own, "{what}: the UUID");
    holds(&fs, &all[..5], what);

    // The same with a footer that cannot be read.
    let what = "EIO on the footer";
    let fs = base.fork();
    let hook = HookFs::over(&fs);
    hook.set_hook(move |e| match *e {
        Ev::Read { path, offset, len } if *path == table && offset + len as u64 > at => {
            Err(std::io::Error::from_raw_os_error(5))
        }
        _ => Ok(()),
    });
    let r = repair(hook, dir(), &repair_opts(false, false));
    let r = r.unwrap_or_else(|e| panic!("{what}: repair: {e}"));
    assert!(r.lost(), "{what}: the log: {}", r.to_json());
    holds(&fs, &all[..5], what);
}

/// A tie says how many tables had no vote.
#[test]
fn a_tie_counts_the_tables_without_a_footer() {
    let (fs, _) = store(1, true);
    let (table, at) = footer_page(&fs);
    let mut t = fs.read_all(&table).expect("read");
    t[at as usize + 100] ^= 1;
    rewrite(&fs, &table, &t);
    let (stray, b, _) = others_segment(&fs);
    plant(&fs, &stray, &b);
    lose_manifest(&fs);
    let text = refused(&fs, false, "a tie");
    assert!(text.contains("1 table "), "the damaged table: {text}");
}

/// The store's own log with its header, and so its key, destroyed, beside
/// another store's, which wins the vote: nothing says whose the bytes are,
/// so they are lost, named and kept. One that is only a header, or empty,
/// held nothing.
#[test]
fn a_log_with_a_destroyed_header_beside_another_stores_is_lost() {
    let (base, _) = store(1, false);
    let (other, theirs) = store(3, false);
    let (path, clean) = segment(&base);
    let (stray, b, _) = others_segment(&base);
    let above = dir().join("wal").join("0000000000001000.log");
    assert!(path < stray && stray < above, "fixture: the numbers");
    plant(&base, &stray, &b);
    lose_manifest(&base);
    let mut zeroed = clean;
    zeroed[..WAL_HEADER_LEN].fill(0);
    for (place, at) in [("below", &path), ("above", &above)] {
        for len in [zeroed.len(), WAL_HEADER_LEN, 0] {
            let what = format!("{place} the other's log, {len} B");
            let fs = base.fork();
            fs.remove(&path).expect("remove");
            plant(&fs, at, &zeroed[..len]);
            let start = fs.fork();
            let dry = repair(arc(&fs), dir(), &repair_opts(false, true)).expect("dry run");
            let r = repaired(&fs, false, &what);
            assert_eq!(r.left_out, dry.left_out, "{what}: the dry run");
            assert_eq!(r.wal, dry.wal, "{what}: the dry run");
            assert_eq!(uuid(&fs)[..8], uuid(&other)[..8], "{what}: the key");
            holds(&fs, &theirs, &what);
            if len <= WAL_HEADER_LEN {
                assert!(
                    !r.lost() && r.left_out.is_empty(),
                    "{what}: {}",
                    r.to_json()
                );
                continue;
            }
            let name = at.file_name().unwrap().to_str().unwrap();
            assert!(r.lost(), "{what}: {}", r.to_json());
            assert_eq!(r.wal.bytes_lost, len as u64, "{what}: bytes lost");
            assert_eq!(r.left_out.len(), 1, "{what}: {}", r.to_json());
            assert_eq!(r.left_out[0].name, format!("wal/{name}"), "{what}");
            let kept = r.left_out[0].lost_name.as_ref().expect("its name in lost/");
            let kept = fs.read_all(&dir().join("lost").join(kept)).expect("lost/");
            assert!(kept == zeroed, "{what}: its bytes in lost/");
            assert!(!repaired(&fs, false, &what).lost(), "{what}: a rerun");

            // Cut by a power loss anywhere, and opened: the bytes are there.
            for cut in 0.. {
                assert!(cut < 1_000, "{what}: the repair never ended");
                let fs = start.fork();
                fs.cut_power_after(cut);
                drop(repair(arc(&fs), dir(), &repair_opts(false, false)));
                let done = !fs.is_powered_off();
                let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(cut));
                drop(verify_util::open(&img, verify_util::opts()));
                let kept = tree(&img, dir()).values().any(|x| *x == zeroed);
                assert!(kept, "{what}: gone after a cut at {cut}");
                if done {
                    break;
                }
            }
        }
    }
}

/// An error of the disk names the file, and keeps its kind. The hook's error,
/// unlike `SimFs`'s own faults, does not name it itself.
#[test]
fn an_io_error_names_the_file() {
    let kind = ErrorKind::PermissionDenied;
    for (open, of_table, rebuild) in [
        (true, true, false),
        (false, true, false),
        (false, true, true),
        (true, false, false),
        (false, false, false),
    ] {
        let (fs, _) = store(1, true);
        let path = if of_table {
            sim_tables(&fs).swap_remove(0).path
        } else {
            segment(&fs).0
        };
        if !rebuild {
            lose_manifest(&fs);
        }
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        let what = format!("{name}, on open {open}, rebuild_manifest {rebuild}");
        let hook = HookFs::over(&fs);
        hook.set_hook(move |e| match e {
            Ev::Open(p) if open && **p == path => Err(kind.into()),
            Ev::Read { path: p, .. } if !open && **p == path => Err(kind.into()),
            _ => Ok(()),
        });
        match repair(hook, dir(), &repair_opts(rebuild, false)) {
            Err(Error::Io(e)) => {
                assert_eq!(e.kind(), kind, "{what}: {e}");
                assert!(e.to_string().contains(&name), "{what}: {e}");
            }
            r => panic!("{what}: {r:?}"),
        }
    }
}
