//! Slice 059c §4 test 5 (`the design notes`): the manifest
//! lost.
//!
//! - **CURRENT damaged, the manifest damaged, or `rebuild_manifest`** on the
//!   fixture (no obsolete table left over): the rebuild reads the model
//!   exactly; `manifest_rebuilt` and `leftover_risk` are true; nothing is
//!   lost; every table is an input, with no level; the original store
//!   UUID is kept; a write after the repair gets a seq above `last_seq`.
//! - **A table of another store** (built in `/other` on the same file
//!   system, so its UUID differs; copied into the store under a number
//!   above every other) is left out and reported as `ForeignStore`; its
//!   keys do not read; it is not lost (it was never this store's), and its
//!   file is kept (in the directory or in `lost/`).
//! - **A table whose footer does not parse** is left out, reported as
//!   `UnreadableIdentity`, and moved to `lost/` (byte for byte); `lost()`
//!   is true; keys outside its range read the model.

mod audit_util;
mod bg_util;
mod repair_util;
mod verify_util;

use std::collections::BTreeSet;
use std::path::Path;

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::manifest;
use gluon_storage::repair::{LeftOutReason, RepairReport};
use gluon_storage::{Db, WriteBatch};

use repair_util::{
    N, TableInfo, arc, assert_inputs, assert_verify_and_compact, assert_whole, check_reads, dir,
    fill, flip, key, key_index, lost_files, model, opts, reopen, ropts, run_repair, sim_tables,
    store_uuid, table_contents_present, table_name, table_report,
};

/// The checks every rebuild of the clean fixture passes.
fn check_rebuilt(fs: &SimFs, ts: &[TableInfo], uuid: [u8; 16], r: &RepairReport, ctx: &str) {
    let show = format!("{ctx}; report {r:?}");
    assert!(r.manifest_rebuilt, "{show}: manifest_rebuilt");
    assert!(
        r.leftover_risk,
        "{show}: leftover_risk with the manifest rebuilt"
    );
    assert!(!r.dry_run, "{show}: dry_run");
    assert_inputs(r, ts, false, &show);
    for t in ts {
        assert_whole(table_report(r, t.meta.number, &show), t, &show);
    }
    let table_max = ts
        .iter()
        .map(|t| t.footer.max_seq.max(t.footer.rd.map_or(0, |x| x.max_seq)))
        .max()
        .unwrap_or(0);
    assert!(
        r.last_seq >= table_max,
        "{show}: last_seq {} below a table's max seq {table_max}",
        r.last_seq
    );
    let st = manifest::recover(&arc(fs), dir())
        .unwrap_or_else(|e| panic!("{ctx}: the rebuilt manifest does not recover: {e}"));
    assert_eq!(st.identity.store_uuid, uuid, "{ctx}: the store UUID");
    assert_eq!(st.last_seq, r.last_seq, "{ctx}: the manifest's last_seq");
}

fn reads_model(fs: &SimFs, r: &RepairReport, ctx: &str) {
    let m = model();
    let db = reopen(fs, ctx);
    let none = BTreeSet::<u64>::new();
    check_reads(
        &db,
        &|i| m.get(&i).cloned().flatten(),
        &|i| none.contains(&i),
        ctx,
    );
    let s = db
        .put(b"after-repair", b"v")
        .unwrap_or_else(|e| panic!("{ctx}: put after repair: {e}"));
    assert!(
        s > r.last_seq,
        "{ctx}: new seq {s} not above {}",
        r.last_seq
    );
    assert_verify_and_compact(&db, ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

/// The current manifest's file name.
fn current_manifest(fs: &SimFs) -> String {
    let c = fs
        .read_all(&dir().join("CURRENT"))
        .expect("test: read CURRENT");
    let s = String::from_utf8(c).expect("test: CURRENT is text");
    s.lines()
        .next()
        .expect("test: CURRENT's first line")
        .to_owned()
}

fn clean_rebuild(damage: &dyn Fn(&SimFs) -> String, flag: bool) {
    let fs = repair_util::fresh();
    let ts = sim_tables(&fs);
    let uuid = store_uuid(&fs);
    let what = damage(&fs);
    if !flag {
        assert!(
            manifest::recover(&arc(&fs), dir()).is_err(),
            "test bug: the manifest still recovers after {what}"
        );
    }
    let mut ro = ropts();
    ro.rebuild_manifest = flag;
    let ctx = format!("manifest lost ({what})");
    let r = run_repair(&fs, &ro, &ctx);
    check_rebuilt(&fs, &ts, uuid, &r, &ctx);
    let show = format!("{ctx}; report {r:?}");
    assert!(!r.lost(), "{show}: lost() with nothing lost");
    assert!(r.left_out.is_empty(), "{show}: tables left out");
    assert!(
        r.possible_resurrection.is_empty(),
        "{show}: possible_resurrection with nothing lost"
    );
    assert_eq!(r.wal.bytes_lost, 0, "{show}: WAL bytes lost");
    reads_model(&fs, &r, &ctx);
}

#[test]
fn current_damaged() {
    clean_rebuild(
        &|fs| {
            // Bit 4 of the manifest name's first hex digit.
            flip(&*arc(fs), &dir().join("CURRENT"), 9);
            "CURRENT damaged".into()
        },
        false,
    );
}

#[test]
fn manifest_damaged() {
    clean_rebuild(
        &|fs| {
            let name = current_manifest(fs);
            flip(&*arc(fs), &dir().join(&name), 0x10);
            format!("{name} header damaged")
        },
        false,
    );
}

#[test]
fn rebuild_flag_on_an_intact_store() {
    clean_rebuild(&|_| "rebuild_manifest on an intact store".into(), true);
}

/// Builds a small store of another UUID in `/other` on a file system of
/// its own (two nonces drawn first, so its UUID differs from the
/// fixture's; fresh keys `50,000..`), flushing until a table number
/// exceeds `above`; returns the newest table's file name and bytes.
fn foreign_table(store: &SimFs, above: u64) -> (String, Vec<u8>) {
    let fs = &SimFs::new();
    fs.nonce();
    fs.nonce();
    let other = Path::new("/other");
    let db = Db::open(arc(fs), other, opts()).expect("test: open /other");
    let mut round = 0u64;
    loop {
        let mut b = WriteBatch::new();
        for j in 0..20u64 {
            let i = 50_000 + round * 20 + j;
            b.put(&key(i), &fill(i, 100));
        }
        db.write(&b, true).expect("test: write /other");
        db.flush().expect("test: flush /other");
        let st = manifest::recover(&arc(fs), other).expect("test: /other manifest");
        let newest = st.levels.iter().flatten().map(|m| m.number).max();
        if newest.is_some_and(|n| n > above) {
            break;
        }
        round += 1;
        assert!(round < 500, "test bug: /other never passed number {above}");
    }
    db.close().expect("test: close /other");
    let st = manifest::recover(&arc(fs), other).expect("test: /other manifest");
    assert_ne!(
        st.identity.store_uuid,
        store_uuid(store),
        "test bug: /other has the store's UUID"
    );
    let n = st
        .levels
        .iter()
        .flatten()
        .map(|m| m.number)
        .max()
        .expect("a table");
    let name = table_name(n);
    let bytes = fs.read_all(&other.join(&name)).expect("test: read");
    (name, bytes)
}

/// Every number in the store directory and in `lost/` (tables, WAL
/// segments, manifests).
fn numbers_used(fs: &SimFs) -> u64 {
    let mut names = fs.list(dir()).unwrap_or_default();
    names.extend(fs.list(&dir().join("wal")).unwrap_or_default());
    names.extend(lost_files(fs).into_keys());
    names
        .iter()
        .filter_map(|n| {
            let hex: String = n
                .trim_start_matches("MANIFEST-")
                .chars()
                .take_while(char::is_ascii_hexdigit)
                .collect();
            (hex.len() == 16)
                .then(|| u64::from_str_radix(&hex, 16).ok())
                .flatten()
        })
        .max()
        .unwrap_or(0)
}

#[test]
fn foreign_table_is_left_out() {
    let fs = repair_util::fresh();
    let ts = sim_tables(&fs);
    let uuid = store_uuid(&fs);
    let (name, bytes) = foreign_table(&fs, numbers_used(&fs));
    {
        let mut f = fs.create(&dir().join(&name)).expect("test: create");
        f.append(&bytes).expect("test: append");
        f.sync().expect("test: sync");
        fs.sync_dir(dir()).expect("test: sync_dir");
    }
    let mut ro = ropts();
    ro.rebuild_manifest = true;
    let ctx = format!("foreign table {name}");
    let r = run_repair(&fs, &ro, &ctx);
    let show = format!("{ctx}; report {r:?}");
    check_rebuilt(&fs, &ts, uuid, &r, &ctx);
    assert_eq!(r.left_out.len(), 1, "{show}: tables left out");
    assert_eq!(r.left_out[0].name, name, "{show}: the table left out");
    assert_eq!(
        r.left_out[0].reason,
        LeftOutReason::ForeignStore,
        "{show}: the reason"
    );
    assert!(
        !r.lost(),
        "{show}: lost(): another store's table is none of this store's data"
    );
    reads_model(&fs, &r, &ctx);
    let db = reopen(&fs, &ctx);
    for i in 50_000..50_040u64 {
        assert_eq!(
            db.get(&key(i))
                .unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}")),
            None,
            "{ctx}: key {i} of the foreign table reads"
        );
    }
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    assert!(
        table_contents_present(&*arc(&fs)).contains(&audit_util::table_content(&bytes)),
        "{ctx}: the foreign table is gone (neither in the directory nor in lost/)"
    );
}

#[test]
fn unreadable_footer_is_left_out_and_moved_to_lost() {
    let fs = repair_util::fresh();
    let all = sim_tables(&fs);
    let uuid = store_uuid(&fs);
    let deep = all.iter().map(|t| t.level).max().unwrap_or(0);
    let t = all
        .iter()
        .filter(|t| t.level == deep && t.footer.rd.is_none())
        .nth(1)
        .cloned()
        .expect("test bug: no second deepest table without range deletes");
    let damaged = flip(
        &*arc(&fs),
        &t.path,
        u64::from(t.footer_page()) * 4096 + 0x70,
    );
    let ts: Vec<TableInfo> = all
        .iter()
        .filter(|x| x.meta.number != t.meta.number)
        .cloned()
        .collect();
    let mut ro = ropts();
    ro.rebuild_manifest = true;
    let ctx = format!("unreadable footer of {}", t.name);
    let r = run_repair(&fs, &ro, &ctx);
    let show = format!("{ctx}; report {r:?}");
    check_rebuilt(&fs, &ts, uuid, &r, &ctx);
    assert_eq!(r.left_out.len(), 1, "{show}: tables left out");
    let lo = &r.left_out[0];
    assert_eq!(lo.name, t.name, "{show}: the table left out");
    assert_eq!(
        lo.reason,
        LeftOutReason::UnreadableIdentity,
        "{show}: the reason"
    );
    let ln = lo
        .lost_name
        .as_ref()
        .unwrap_or_else(|| panic!("{show}: the unreadable table was not moved to lost/"));
    assert_eq!(
        lost_files(&*arc(&fs)).get(ln),
        Some(&damaged),
        "{show}: lost/{ln} is not the unreadable table byte for byte"
    );
    assert!(
        !fs.exists(&t.path),
        "{show}: the unreadable table is still in the directory"
    );
    assert!(r.lost(), "{show}: lost() with a table left out unreadable");

    // Keys outside the table's range read the model.
    let lo_i = key_index(&t.meta.smallest).expect("a fixture key");
    let hi_i = key_index(&t.meta.largest).expect("a fixture key");
    let m = model();
    let db = reopen(&fs, &ctx);
    check_reads(
        &db,
        &|i| m.get(&i).cloned().flatten(),
        &|i| (lo_i..=hi_i).contains(&i),
        &ctx,
    );
    assert!(hi_i < N, "test bug: range {lo_i}..={hi_i}");
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}
