//! The report of a repair names every key it could not recover when a table's
//! file is cut short, or is gone and had no upper bound.

mod audit_util;
mod bg_util;
mod repair_util;
mod verify_util;

use gluon_storage::Db;
use gluon_storage::fs::{Fs, SimFs};

use repair_util::{
    PAGE, TableInfo, arc, dir, fill, key, opts, reopen, rewrite, ropts, run_repair, sim_tables,
};

const KEYS: u64 = 1_500;

/// Small enough to be stored inline: the table has key pages only.
fn value(i: u64) -> Vec<u8> {
    fill(i, 200)
}

/// A closed store of one table with keys `0..KEYS`, and a range delete from
/// `unbounded_from` up, if any, below them in age.
fn store(unbounded_from: Option<u64>) -> (SimFs, TableInfo) {
    let fs = SimFs::new();
    let db = Db::open(arc(&fs), dir(), opts()).expect("open");
    if let Some(i) = unbounded_from {
        db.delete_range(&key(i), None).expect("delete_range");
    }
    for i in 0..KEYS {
        db.put(&key(i), &value(i)).expect("put");
    }
    db.flush().expect("flush");
    db.close().expect("close");
    let ts = sim_tables(&fs);
    assert_eq!(ts.len(), 1, "test bug: want one table");
    (fs, ts.into_iter().next().unwrap())
}

/// The file ends after a whole key page, so every page left verifies: only
/// the manifest's entry count shows the loss. The last page left is a key page
/// too, not a footer.
#[test]
fn a_table_cut_between_key_pages_is_reported_and_salvaged_to_its_last_page() {
    let (base, t) = store(None);
    for pages in [1u64, 2, 20] {
        let ctx = format!("cut to {pages} pages");
        assert!(
            pages < u64::from(t.footer.group_pages),
            "test bug: {ctx} of {}",
            t.footer.group_pages
        );
        let fs = base.fork();
        rewrite(&fs, &t.path, &t.bytes[..(pages * PAGE) as usize]);
        let r = run_repair(&fs, &ropts(), &ctx);
        assert!(r.lost(), "{ctx}: reported as nothing lost: {r:?}");
        let db = reopen(&fs, &ctx);
        let mut read = 0u64;
        for i in 0..KEYS {
            match db.get(&key(i)).expect("get") {
                Some(v) => {
                    assert_eq!(v[..], value(i)[..], "{ctx}: key {i}");
                    assert_eq!(read, i, "{ctx}: a hole before key {i}");
                    read += 1;
                }
                None => assert!(
                    r.possible_resurrection.iter().any(|x| x.contains(&key(i))),
                    "{ctx}: key {i} is gone and in no reported range"
                ),
            }
        }
        // The keys of all the pages left, within half a page.
        let all = u64::from(t.footer.group_pages);
        assert!(
            2 * read * all > (2 * pages - 1) * KEYS,
            "{ctx}: only {read} keys read"
        );
    }
}

/// A lost table with a range delete that has no end hid keys above its own
/// largest key: the lost range has no end either.
#[test]
fn a_lost_table_with_an_unbounded_range_delete_loses_an_unbounded_range() {
    let (fs, t) = store(Some(100));
    fs.remove(&t.path).unwrap();
    fs.sync_dir(dir()).unwrap();
    let r = run_repair(&fs, &ropts(), "table gone");
    let above = key(KEYS + 1);
    assert!(
        r.tables
            .iter()
            .any(|x| x.lost_ranges.iter().any(|l| l.contains(&above))),
        "no lost range holds a key above the table's points: {:?}",
        r.tables
    );
}
