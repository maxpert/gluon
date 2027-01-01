//! `Db::verify` of tables: nothing to say about a good store, and one
//! problem at least, at the right place, for damage in each part of the file.

mod frame_fix_util;

use frame_fix_util::*;
use gluon_storage::Db;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::verify::{ProblemKind as P, VerifyReport};

/// Opens the good store, puts the damage in under it, and checks it: an open
/// refuses some damage itself.
fn verify_with(fs: &SimFs, change: impl FnOnce(&SimFs)) -> VerifyReport {
    let fs = fs.fork();
    let mut o = opts(true);
    o.background = gluon_storage::db::Background::Inline;
    let db: Db = open(&fs, o);
    change(&fs);
    db.verify().unwrap()
}

fn problems(r: &VerifyReport) -> Vec<(P, u64, &str)> {
    r.problems
        .iter()
        .map(|p| (p.kind, p.offset.unwrap_or(0), p.detail.as_str()))
        .collect()
}

#[test]
fn a_good_store_is_clean() {
    let (fs, m) = mixed();
    let ids = metas(&fs);
    assert_eq!(ids.len(), 3);
    let r = verify_with(&fs, |_| {});
    assert!(r.is_clean(), "{:?}", r.problems);
    assert_eq!((r.tables, r.table_reports.len()), (3, 3));
    let all: u64 = ids.iter().map(|t| t.size / PAGE as u64).sum();
    assert_eq!(r.pages, all, "every page is read");
    assert!(m.len() > 500);

    for packed in [false, true] {
        let (fs, m, t) = one_table(800, packed);
        assert_eq!(!t.footer.codec.dicts.is_empty(), packed);
        assert!(t.footer.end_values > 0 && t.footer.behind_pages > 0);
        let r = verify_with(&fs, |_| {});
        assert!(r.is_clean(), "{:?}", r.problems);
        assert_eq!(r.pages, t.meta.size / PAGE as u64);
        let c = &r.table_reports[0];
        assert_eq!(c.frames, u64::from(t.footer.frames));
        assert_eq!(c.end_values, t.footer.end_values);
        assert_eq!(c.block_values + c.end_values, m.len() as u64);
        assert_eq!(c.packed_values > 0, packed);
    }
}

/// [`a_flipped_byte_in_each_part`] finds a checker that does not check the bytes of a dictionary.
#[cfg(gluon_canary)]
#[test]
fn a_dictionary_that_is_not_checked_is_noticed() {
    use gluon_storage::verify::canary::{Canary, plant};
    plant(Some(Canary::SkipsDictCheck));
    let found = std::panic::catch_unwind(a_flipped_byte_in_each_part);
    plant(None);
    let text = found.expect_err("the planted bug passed");
    let text = text.downcast_ref::<String>().expect("a message");
    assert!(text.contains("dictionary: "), "{text}");
}

/// One flipped byte in each part, and what is said about it.
#[test]
fn a_flipped_byte_in_each_part() {
    let (fs, _) = mixed();
    let t = tables(&fs).remove(0);
    let (big, _, big_t) = one_table(800, true);
    let f = with_cut(&big_t)[1];
    let start = f.page as usize * PAGE;
    let (pieces, list, _) = cut_value(&big_t, f);
    let last_piece = *pieces.last().unwrap();
    // A byte of the room between the last piece and the list of some value.
    let free = with_cut(&big_t)
        .into_iter()
        .map(|f| cut_value(&big_t, f).1 - 1);
    let free = free.into_iter().find(|&at| big_t.bytes[at] == 0);

    let at = |t: &Table, name: &str| part(t, name).start + 100;
    let cases: Vec<(&str, &SimFs, &Table, usize, P, &str)> = vec![
        (
            "range tombstones",
            &fs,
            &t,
            at(&t, "range tombstone"),
            P::Checksum,
            "range tombstone page",
        ),
        (
            "dictionary",
            &big,
            &big_t,
            at(&big_t, "dictionary"),
            P::Checksum,
            "dictionary slot 1",
        ),
        (
            "filter",
            &big,
            &big_t,
            at(&big_t, "filter"),
            P::Checksum,
            "filter page",
        ),
        (
            "note",
            &big,
            &big_t,
            at(&big_t, "note"),
            P::Checksum,
            "note page",
        ),
        (
            "index",
            &big,
            &big_t,
            at(&big_t, "index"),
            P::Checksum,
            "index page",
        ),
        (
            "footer",
            &big,
            &big_t,
            at(&big_t, "footer"),
            P::Checksum,
            "footer",
        ),
        (
            "magic",
            &big,
            &big_t,
            part(&big_t, "footer").start,
            P::Checksum,
            "footer",
        ),
        (
            "frame header",
            &big,
            &big_t,
            start + 9,
            P::Checksum,
            "checksum",
        ),
        (
            "key block",
            &big,
            &big_t,
            start + 16 + 30,
            P::Checksum,
            "checksum",
        ),
        (
            "value block",
            &big,
            &big_t,
            start + PAGE - 200,
            P::Checksum,
            "checksum",
        ),
        ("piece", &big, &big_t, last_piece + 5, P::Checksum, "piece"),
        (
            "sum of a piece",
            &big,
            &big_t,
            last_piece - 3,
            P::Checksum,
            "piece",
        ),
        ("list", &big, &big_t, list + 1, P::Checksum, "lengths"),
    ];
    for (name, fs, t, at, kind, text) in cases {
        let r = verify_with(fs, |fs| rewrite_flipped(fs, t, at));
        let all = problems(&r);
        let page = (at / PAGE) as u64;
        assert!(
            r.problems.iter().all(|p| p.file.ends_with(&t.name)),
            "{name}: {all:?}"
        );
        assert!(
            all.iter().any(|p| p.0 == kind && p.2.contains(text)),
            "{name}: {all:?}"
        );
        // Only a problem with a dictionary names one.
        let dict = (name == "dictionary").then_some((at / PAGE, 1));
        let fault = |p: &gluon_storage::verify::Problem| {
            p.fault
                .as_ref()
                .map(|f| (f.page as usize, usize::from(f.slot)))
        };
        assert_eq!(r.problems.iter().find_map(fault), dict, "{name}: {all:?}");
        // The place is that of the page, or of the frame that names it.
        let near = all.iter().any(|p| {
            let p = p.1 / PAGE as u64;
            p <= page && page - p <= 64
        });
        assert!(near, "{name} at page {page}: {all:?}");
    }
    let free = free.expect("fixture: free room in front of a list");
    let r = verify_with(&big, |fs| rewrite_flipped(fs, &big_t, free));
    let all = problems(&r);
    assert!(
        all.len() == 1 && all[0].0 == P::Structure && all[0].2.contains("is not 0"),
        "{all:?}"
    );
}

fn rewrite_flipped(fs: &SimFs, t: &Table, at: usize) {
    let mut b = t.bytes.clone();
    b[at] ^= 0x10;
    rewrite_open(fs, t, &b);
}

/// New bytes for the file that an open store reads by its name again.
fn rewrite_open(fs: &SimFs, t: &Table, b: &[u8]) {
    rewrite(fs, &t.path, b);
}

/// No byte of a table is outside the check: a flipped one is found wherever it is.
/// Every 131st byte, so every part and every kind of byte of a frame is among them.
#[test]
fn no_byte_is_left_out() {
    let (fs, _, t) = one_table(60, true);
    let db = open(&fs, opts(true));
    assert!(db.verify().unwrap().is_clean());
    for at in (0..t.bytes.len()).step_by(131) {
        rewrite_flipped(&fs, &t, at);
        let r = db.verify().unwrap();
        assert!(!r.is_clean(), "byte {at} of {}", t.bytes.len());
    }
    rewrite(&fs, &t.path, &t.bytes);
    assert!(db.verify().unwrap().is_clean());
}

/// Damage that leaves every other part readable is said once, not once for each
/// part that names it; and a second place is still found behind the first.
#[test]
fn the_check_goes_on_behind_damage() {
    let (fs, _, t) = one_table(800, true);
    let cut = with_cut(&t);
    // The last byte of its first page is one of the frame, wherever that starts.
    let byte = |i: usize| (cut[i].page as usize + 1) * PAGE - 1;
    let (a, b) = (byte(0), byte(2));
    let index = part(&t, "index").start;
    let r = verify_with(&fs, |fs| {
        let mut x = t.bytes.clone();
        (x[a], x[b]) = (!x[a], !x[b]);
        rewrite_open(fs, &t, &x);
    });
    let all = problems(&r);
    let at: Vec<u64> = all.iter().map(|p| p.1).collect();
    assert_eq!(at.len(), 2, "{all:?}");
    assert!(
        at.iter()
            .zip([a, b])
            .all(|(&x, y)| x / 4096 == y as u64 / 4096)
    );
    // Without the index the frames are still read.
    let r = verify_with(&fs, |fs| {
        let mut x = t.bytes.clone();
        (x[index + 40], x[b]) = (!x[index + 40], !x[b]);
        rewrite_open(fs, &t, &x);
    });
    let all = problems(&r);
    assert!(all.len() == 2 && all[1].2.contains("damaged"), "{all:?}");
}

#[test]
fn a_file_that_is_cut_empty_or_gone() {
    let (fs, _, t) = one_table(200, true);
    let one = |kind, change: &dyn Fn(&SimFs)| {
        let r = verify_with(&fs, change);
        let all = problems(&r);
        assert!(all.len() == 1 && all[0].0 == kind, "{all:?}");
    };
    let half = t.bytes.len() / PAGE / 2 * PAGE;
    one(P::Mismatch, &|fs| rewrite_open(fs, &t, &t.bytes[..half]));
    one(P::Mismatch, &|fs| rewrite_open(fs, &t, &[]));
    one(P::Missing, &|fs| fs.remove(&t.path).unwrap());
    one(P::Checksum, &|fs| {
        let mut b = t.bytes.clone();
        let at = b.len() - PAGE;
        b[at..].fill(0);
        rewrite_open(fs, &t, &b);
    });
}

/// The manifest says other things than the table. An open refuses such a store, so
/// the file changes under an open one: for a table of the same identity, whose keys
/// are others.
#[test]
fn a_record_that_does_not_fit_the_table() {
    let (fs, _, t) = one_table(200, true);
    let (_, _, other) = one_table_from(1, 200, true);
    let same = |t: &Table| (id_of(&t.meta), t.bytes.len());
    assert_eq!(same(&t), same(&other), "fixture");
    let r = verify_with(&fs, |fs| rewrite_open(fs, &t, &other.bytes));
    let all = problems(&r);
    let bounds = |p: &(P, u64, &str)| p.0 == P::Bounds && p.2.contains("bounds");
    assert!(all.iter().any(bounds), "{all:?}");
}
