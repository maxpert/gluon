//! The repair of tables: a good table keeps every row; a damaged one
//! gives back every row whose frame, block and pieces are still right, and what is
//! lost is named.

mod bg_util;
mod frame_fix_util;

use std::collections::BTreeSet;
use std::path::Path;

use bg_util::{Ev, HookFs};
use frame_fix_util::*;
use gluon_storage::Options;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::manifest;
use gluon_storage::repair::{RepairOptions, RepairReport, repair};

/// Repairs `fs` and checks the store it leaves: the keys that miss their value in
/// `m` are exactly `lost`, all others read, the check of the store is clean, its
/// tables hold frames, and the originals are in `lost/`.
#[track_caller]
fn repaired(
    fs: &SimFs,
    m: &Model,
    lost: &BTreeSet<Vec<u8>>,
    o: &Options,
    what: &str,
) -> RepairReport {
    let before: Vec<Vec<u8>> = metas(fs)
        .iter()
        .filter_map(|t| {
            fs.read_all(&dir().join(format!("{:016x}.gtb", t.number)))
                .ok()
        })
        .collect();
    let r = repair(arc(fs), dir(), &RepairOptions::new(o.clone()))
        .unwrap_or_else(|e| panic!("{what}: {e}"));
    check(fs, m, lost, what);
    let kept: Vec<Vec<u8>> = fs
        .list(&dir().join("lost"))
        .unwrap()
        .iter()
        .map(|n| fs.read_all(&dir().join("lost").join(n)).unwrap())
        .collect();
    for b in &before {
        assert!(kept.contains(b), "{what}: an original is gone");
    }
    // Every lost row is named: by a range, or among the lost values.
    let ranges: Vec<_> = r
        .tables
        .iter()
        .flat_map(|t| t.lost_ranges.clone())
        .collect();
    let alone = lost.iter().filter(|k| !within(&ranges, k)).count() as u64;
    let values: u64 = r.tables.iter().map(|t| t.values_lost).sum();
    assert!(
        alone <= values,
        "{what}: {alone} rows lost without a word, {values} values"
    );
    assert_eq!(r.lost(), !lost.is_empty(), "{what}: {r:?}");
    r
}

#[track_caller]
fn check(fs: &SimFs, m: &Model, lost: &BTreeSet<Vec<u8>>, what: &str) {
    for t in metas(fs) {
        let path = dir().join(format!("{:016x}.gtb", t.number));
        assert!(holds_frames(fs, &path), "{what}: an output without frames");
    }
    let db = open(fs, opts(true));
    let v = db.verify().unwrap();
    assert!(v.is_clean(), "{what}: {:?}", v.problems);
    let mut missing = BTreeSet::new();
    for (k, v) in m {
        match db.get(k).unwrap() {
            Some(got) => assert!(got == *v, "{what}: another value of {k:?}"),
            None => {
                missing.insert(k.clone());
            }
        }
    }
    let show = |s: &BTreeSet<Vec<u8>>| -> Vec<String> {
        s.iter()
            .map(|k| String::from_utf8_lossy(k).into())
            .collect()
    };
    assert!(
        missing == *lost,
        "{what}: lost {:?}, not {:?}",
        show(&missing),
        show(lost)
    );
    // Nothing comes back that was deleted.
    let all = db.scan(b"", None, usize::MAX).unwrap();
    assert_eq!(all.len(), m.len() - lost.len(), "{what}");
    db.close().unwrap();
}

fn none() -> BTreeSet<Vec<u8>> {
    BTreeSet::new()
}

fn rows_of(f: &FrameInfo) -> BTreeSet<Vec<u8>> {
    (f.first..f.first + f.rows).map(key).collect()
}

fn end_of(f: &FrameInfo) -> BTreeSet<Vec<u8>> {
    [key(f.end_row().unwrap())].into()
}

#[test]
fn a_good_store_keeps_every_row() {
    let (fs, m) = mixed();
    for o in [options(1 << 20), opts(true), opts(false)] {
        let fs = fs.fork();
        let r = repaired(&fs, &m, &none(), &o, "good");
        assert_eq!(r.tables.len(), 3);
        assert!(
            r.tables
                .iter()
                .all(|t| t.lost_ranges.is_empty() && t.values_lost == 0)
        );
    }
}

#[test]
fn a_dry_run_says_the_same_and_changes_nothing() {
    let (fs, _, t) = one_table(800, true);
    let fs = flipped(&fs, &t, &[t.frames[3].page as usize * PAGE + 60]);
    let mut o = RepairOptions::new(opts(true));
    o.dry_run = true;
    let ops = fs.mutating_ops();
    let dry = repair(arc(&fs), dir(), &o).unwrap();
    assert_eq!(fs.mutating_ops(), ops);
    o.dry_run = false;
    let real = repair(arc(&fs), dir(), &o).unwrap();
    assert_eq!(dry.tables, real.tables);
    assert_eq!(dry.output_tables, real.output_tables);
}

/// The manifest is lost too: the tables come from their footers.
#[test]
fn a_lost_manifest() {
    let (fs, m, t) = one_table(800, true);
    let mut o = RepairOptions::new(opts(true));
    o.rebuild_manifest = true;
    let a = fs.fork();
    let r = repair(arc(&a), dir(), &o).unwrap();
    assert!(
        r.manifest_rebuilt && r.left_out.is_empty() && !r.lost(),
        "{r:?}"
    );
    check(&a, &m, &none(), "rebuilt");
    // Without its footer nothing says whose table it is: it is left out, whole.
    let last = t.bytes.len() - PAGE;
    let b = flipped(&fs, &t, &[last + 100]);
    let r = repair(arc(&b), dir(), &o).unwrap();
    assert_eq!(r.left_out.len(), 1, "{r:?}");
    let name = r.left_out[0].lost_name.clone().unwrap();
    assert!(b.exists(&dir().join("lost").join(name)));
}

/// Damage in the parts that a repair does not need, or finds elsewhere, loses
/// nothing.
#[test]
fn damage_that_loses_nothing() {
    for packed in [false, true] {
        let (fs, m, t) = one_table(800, packed);
        for name in ["filter", "index", "note"] {
            let fs = flipped(&fs, &t, &[part(&t, name).start + 100]);
            repaired(&fs, &m, &none(), &opts(packed), name);
        }
        // The list of a cut value: the note has the same lengths. A list in the first
        // page of its frame is under the frame's checksum: with it, the frame is lost.
        let behind = |f: &&FrameInfo| cut_value(&t, f).1 >= (f.page as usize + 1) * PAGE;
        let cut: Vec<_> = with_cut(&t).into_iter().filter(behind).collect();
        let (_, list, _) = cut_value(&t, cut[1]);
        repaired(
            &flipped(&fs, &t, &[list + 1]),
            &m,
            &none(),
            &opts(packed),
            "a list",
        );
        // All lists of all cut values.
        let all: Vec<usize> = cut.iter().map(|f| cut_value(&t, f).1).collect();
        repaired(
            &flipped(&fs, &t, &all),
            &m,
            &none(),
            &opts(packed),
            "all lists",
        );
    }
    // Neither index, note nor footer: the frames alone give back every row. The
    // values are not packed with a dictionary here.
    let (fs, m, t) = one_table(800, false);
    let at = |name| part(&t, name).start + 100;
    let fs = flipped(
        &fs,
        &t,
        &[at("index"), at("note"), at("footer"), at("filter")],
    );
    repaired(&fs, &m, &none(), &opts(false), "index, note and footer");
}

/// A damaged frame loses its rows, and no other's.
#[test]
fn a_damaged_frame() {
    let (fs, m, t) = one_table(800, true);
    let cut = with_cut(&t)[1];
    let plain = t
        .frames
        .iter()
        .skip(4)
        .find(|f| f.value.is_empty())
        .unwrap();
    let last = t.frames.last().unwrap();
    for (what, f) in [
        ("cut", cut),
        ("plain", plain),
        ("first", &t.frames[0]),
        ("last", last),
    ] {
        for (at, of) in [
            (3, "checksum"),
            (9, "header"),
            (60, "key block"),
            (PAGE - 60, "block"),
        ] {
            let place = f.page as usize * PAGE;
            let what = format!("{what}: {of}");
            // A frame in the rest of a page has its header elsewhere.
            let start = (place..place + PAGE)
                .step_by(16)
                .find(|&p| starts_at(&t, f, p));
            let at = if at == PAGE - 60 {
                place + at
            } else {
                start.unwrap() + at
            };
            let r = repaired(
                &flipped(&fs, &t, &[at]),
                &m,
                &rows_of(f),
                &opts(true),
                &what,
            );
            let r = &r.tables[0];
            assert_eq!(
                (r.values_lost, r.lost_ranges.len()),
                (0, 1),
                "{what}: {r:?}"
            );
            assert_eq!(r.entries_recovered, m.len() as u64 - f.rows, "{what}");
        }
    }
    // Two frames that are apart: two ranges, and what lies between is kept.
    let (a, b) = (&t.frames[2], &t.frames[9]);
    let at = [
        a.page as usize * PAGE + 4_000,
        b.page as usize * PAGE + 4_000,
    ];
    let lost = &rows_of(a) | &rows_of(b);
    let r = repaired(&flipped(&fs, &t, &at), &m, &lost, &opts(true), "two");
    assert_eq!(r.tables[0].lost_ranges.len(), 2);
}

/// Whether frame `f` starts at byte `at`: its first 8 bytes are the checksum of the
/// rest of the page.
fn starts_at(t: &Table, f: &FrameInfo, at: usize) -> bool {
    use xxhash_rust::xxh3::xxh3_64_with_seed;
    let end = (f.page as usize + 1) * PAGE;
    let sum = u64::from_le_bytes(t.bytes[at..at + 8].try_into().unwrap());
    let seed = id_of(&t.meta).seed() ^ (at as u64 / 16);
    end - at > 16 && xxh3_64_with_seed(&t.bytes[at + 8..end], seed) == sum
}

/// A damaged piece loses one value; so does a value whose list and note are both
/// damaged.
#[test]
fn a_damaged_end_value() {
    let (fs, m, t) = one_table(800, true);
    let f = with_cut(&t)[1];
    let (pieces, list, _) = cut_value(&t, f);
    let short = t
        .frames
        .iter()
        .find(|f| f.end_row().is_some_and(|r| len_of(r) == 6_000));
    let short = short.expect("fixture: a value of one piece behind its frame");
    let note = part(&t, "note").start;
    let cases: [(&str, &FrameInfo, Vec<usize>); 5] = [
        ("the first piece", f, vec![pieces[1] + 9]),
        ("the last piece", f, vec![pieces[pieces.len() - 1] + 9]),
        ("the sum of a piece", f, vec![pieces[2] - 1]),
        (
            "a value of one piece",
            short,
            vec![(short.page as usize + 1) * PAGE + 9],
        ),
        ("list and note", f, vec![list, note + 30]),
    ];
    for (what, f, at) in cases {
        let r = repaired(&flipped(&fs, &t, &at), &m, &end_of(f), &opts(true), what);
        let r = &r.tables[0];
        assert_eq!(
            (r.values_lost, r.lost_ranges.len()),
            (1, 0),
            "{what}: {r:?}"
        );
        assert_eq!(r.entries_recovered, m.len() as u64 - 1, "{what}");
    }
}

/// The values packed with a dictionary go with it, if it is damaged or if the
/// footer is lost, which alone says where it is. All others stay.
#[test]
fn a_lost_dictionary_or_footer() {
    let (fs, m, t) = one_table(800, true);
    assert_eq!(t.footer.codec.dicts.len(), 1);
    let last = t.bytes.len() - PAGE;
    for (what, at) in [
        ("dictionary", part(&t, "dictionary").start + 100),
        ("footer", last + 100),
    ] {
        let fs = flipped(&fs, &t, &[at]);
        let r = repair(arc(&fs), dir(), &RepairOptions::new(opts(true))).unwrap();
        let r = &r.tables[0];
        assert_eq!(
            r.entries_recovered + r.values_lost,
            m.len() as u64,
            "{what}"
        );
        // The rows of blocks that are not packed, and those without a value.
        let packed: BTreeSet<Vec<u8>> = t
            .frames
            .iter()
            .flat_map(|f| {
                let of = |b: usize| f.blocks[b].1.then(|| f.rows_of(b));
                (0..f.blocks.len()).filter_map(of).flatten()
            })
            .filter(|&i| len_of(i) > 0)
            .map(key)
            .collect();
        let db = open(&fs, opts(true));
        let mut kept = 0;
        for (k, v) in &m {
            match db.get(k).unwrap() {
                Some(got) => {
                    assert!(got == *v && !packed.contains(k), "{what}: {k:?}");
                    kept += 1;
                }
                None => assert!(within(&r.lost_ranges, k), "{what}: {k:?} is not named"),
            }
        }
        assert_eq!(kept, r.entries_recovered, "{what}");
        assert!(kept > 100 && r.values_lost > 100, "{what}: {kept} kept");
    }
}

/// A file that ends early keeps the frames in front of the cut, and names the range
/// behind them.
#[test]
fn a_file_that_is_cut() {
    let (fs, m, t) = one_table(800, false);
    let cut = with_cut(&t)[2];
    let plain = t.frames.iter().rev().find(|f| f.value.is_empty()).unwrap();
    for (what, page, first) in [
        // Between two frames, and inside a cut value.
        ("between", plain.page, plain.first),
        ("in a value", cut.page + 3, cut.end_row().unwrap()),
        ("nothing left", 0, 0),
    ] {
        let fs = fs.fork();
        rewrite(&fs, &t.path, &t.bytes[..page as usize * PAGE]);
        let lost: BTreeSet<_> = (first..800).map(key).collect();
        let r = repaired_empty(&fs, &m, &lost, what);
        let ranges = &r.tables[0].lost_ranges;
        assert!(within(ranges, &key(799)), "{what}: {ranges:?}");
    }
}

/// As [`repaired`], also for a store that has nothing left.
#[track_caller]
fn repaired_empty(fs: &SimFs, m: &Model, lost: &BTreeSet<Vec<u8>>, what: &str) -> RepairReport {
    let r = repair(arc(fs), dir(), &RepairOptions::new(opts(false)))
        .unwrap_or_else(|e| panic!("{what}: {e}"));
    check(fs, m, lost, what);
    r
}

/// Range tombstones of a frame table still delete what older tables hold; when
/// they are damaged the report says so.
#[test]
fn range_tombstones() {
    let (fs, _) = mixed();
    for t in metas(&fs) {
        let name = format!("{:016x}.gtb", t.number);
        let Some(_) = t.rd else { continue };
        let path = dir().join(name);
        let b = fs.read_all(&path).unwrap();
        let file = fs.open(&path).unwrap();
        let open = gluon_storage::table::Table::open;
        let f = open(file, (b.len() / PAGE) as u32, &id_of(&t)).unwrap();
        let f = f.footer();
        let first = f.index_first - f.note_pages - f.rd.as_ref().unwrap().pages;
        let mut b = b;
        b[first as usize * PAGE + 20] ^= 0x10;
        rewrite(&fs, &path, &b);
        let r = repair(arc(&fs), dir(), &RepairOptions::new(opts(true))).unwrap();
        let r = r.tables.iter().find(|r| r.number == t.number).unwrap();
        assert!(r.range_dels_lost && r.lost_ranges.is_empty(), "{r:?}");
        return;
    }
    panic!("fixture: no range tombstones");
}

/// One flipped byte anywhere: the repair ends, every row it keeps is right, and
/// every other one is named. Every 397th byte of a table.
#[test]
fn any_flipped_byte() {
    let (fs, m, t) = one_table(120, true);
    for at in (0..t.bytes.len()).step_by(397) {
        let fs = flipped(&fs, &t, &[at]);
        let r = repair(arc(&fs), dir(), &RepairOptions::new(opts(true)))
            .unwrap_or_else(|e| panic!("byte {at}: {e}"));
        let r = &r.tables[0];
        let db = open(&fs, opts(true));
        let mut alone = 0;
        for (k, v) in &m {
            match db.get(k).unwrap() {
                Some(got) => assert!(got == *v, "byte {at}: {k:?}"),
                None => alone += u64::from(!within(&r.lost_ranges, k)),
            }
        }
        assert!(
            alone <= r.values_lost,
            "byte {at}: {alone} rows without a word"
        );
        assert!(r.entries_recovered >= 60, "byte {at}: {r:?}");
    }
}

/// Power fails at 20 places of a repair. Then the store is the old one or a
/// repaired one, no original is gone, and a second repair gives the same rows.
#[test]
fn a_crash_in_a_repair() {
    let (base, m, t) = one_table(800, true);
    let f = &t.frames[5];
    let lost = rows_of(f);
    let base = flipped(&base, &t, &[f.page as usize * PAGE + 4_000]);
    let bad = base.read_all(&t.path).unwrap();
    let whole = base.fork();
    let before = whole.mutating_ops();
    repair(arc(&whole), dir(), &RepairOptions::new(opts(true))).unwrap();
    let steps = whole.mutating_ops() - before;
    assert!(steps > 20, "fixture: {steps} steps");
    // Half of them over all of it, half around the switch to the new manifest.
    let cuts = (0..10).map(|i| i * steps / 10).chain(steps - 10..steps);
    let mut rng = SimRng::new(0xF4A5);
    let (mut old, mut new) = (0, 0);
    for cut in cuts {
        let fs = base.fork();
        fs.cut_power_after(cut);
        let _ = repair(arc(&fs), dir(), &RepairOptions::new(opts(true)));
        let fs = fs.crash(CrashKind::PowerLoss, &mut rng);
        let what = format!("cut after {cut} of {steps}");
        let is_old = manifest::recover(&arc(&fs), dir())
            .unwrap_or_else(|e| panic!("{what}: {e}"))
            .levels
            .iter()
            .flatten()
            .any(|x| x.number == t.meta.number);
        let found = |p: &Path| fs.read_all(p).is_ok_and(|b| b == bad);
        let moved = fs.list(&dir().join("lost")).unwrap_or_default();
        assert!(
            found(&t.path) || moved.iter().any(|n| found(&dir().join("lost").join(n))),
            "{what}: the original is gone"
        );
        if is_old {
            old += 1;
            repair(arc(&fs), dir(), &RepairOptions::new(opts(true)))
                .unwrap_or_else(|e| panic!("{what}: again: {e}"));
        } else {
            new += 1;
        }
        check(&fs, &m, &lost, &what);
    }
    assert!(old > 5 && new > 0, "{old} old, {new} new");
}

const VERSIONS: u64 = 4_000;

fn old(i: u64) -> Vec<u8> {
    format!("old{i}").into_bytes()
}

/// A closed store with two tables of the same keys, old values in the lower one,
/// and the upper one. Then a frame of that which starts in the last page of a value
/// that is not cut, and where.
fn two_versions() -> (SimFs, Table, FrameInfo, usize) {
    let s = store::Store::with(opts(false));
    for i in 0..VERSIONS {
        s.db.put(&key(i), &old(i)).unwrap();
    }
    s.db.flush().unwrap();
    for i in 0..VERSIONS {
        s.db.put(&key(i), &phrases(i)).unwrap();
    }
    s.db.flush().unwrap();
    s.db.close().unwrap();
    let fs = s.fs.inner.clone();
    let t = tables(&fs).remove(0);
    let behind = t.frames.windows(2).find_map(|w| {
        let uncut = w[0].end_row().is_some_and(|r| len_of(r) <= 16_384);
        let page = w[1].page as usize * PAGE;
        let at = (page + 16..page + PAGE)
            .step_by(16)
            .find(|&at| uncut && starts_at(&t, &w[1], at))?;
        Some((w[1].clone(), at))
    });
    let (f, at) = behind.expect("fixture: a frame behind a value that is not cut");
    (fs, t, f, at)
}

/// Checks a store of [`two_versions`] after its repair: the rows with their old
/// value are `back`, those without one `gone`, and `r` names all of them and few
/// others.
#[track_caller]
fn old_values_are_named(
    fs: &SimFs,
    r: &RepairReport,
    back: &BTreeSet<Vec<u8>>,
    gone: &BTreeSet<Vec<u8>>,
) {
    let db = open(fs, opts(false));
    let (mut found, mut missing, mut named) = (none(), none(), 0);
    for i in 0..VERSIONS {
        let k = key(i);
        let is_named = within(&r.possible_resurrection, &k);
        named += usize::from(is_named);
        match db.get(&k).unwrap() {
            Some(v) if v == phrases(i) => {}
            Some(v) => {
                assert_eq!(v, old(i));
                assert!(is_named, "row {i} has its old value without a word");
                found.insert(k);
            }
            None => {
                missing.insert(k);
            }
        }
    }
    assert!(found == *back && missing == *gone, "{found:?}, {missing:?}");
    assert!(named < back.len() + 100, "{named} rows are named");
    db.close().unwrap();
}

/// The frame reads as zeros up to the end of its page, as if none had started there:
/// only the number of rows says that it is lost.
#[test]
fn a_zeroed_frame_behind_an_uncut_value() {
    let (fs, t, f, at) = two_versions();
    let mut b = t.bytes.clone();
    b[at..(at / PAGE + 1) * PAGE].fill(0);
    rewrite(&fs, &t.path, &b);
    let r = repair(arc(&fs), dir(), &RepairOptions::new(opts(false))).unwrap();
    old_values_are_named(&fs, &r, &rows_of(&f), &none());
}

/// The same, and another frame is damaged so that the walk sees it: that one does
/// not account for all the missing rows.
#[test]
fn a_zeroed_frame_and_a_damaged_one() {
    let (fs, t, f, at) = two_versions();
    let other = t.frames.iter().rev().skip(9).find(|f| f.value.is_empty());
    let other = other.unwrap();
    let mut b = t.bytes.clone();
    b[at..(at / PAGE + 1) * PAGE].fill(0);
    b[other.page as usize * PAGE + 4_000] ^= 0x10;
    rewrite(&fs, &t.path, &b);
    let r = repair(arc(&fs), dir(), &RepairOptions::new(opts(false))).unwrap();
    let back = &rows_of(&f) | &rows_of(other);
    old_values_are_named(&fs, &r, &back, &none());
}

/// The page with the end of the value and the start of the frame cannot be read:
/// the value is lost, and the rows of the frame are named.
#[test]
fn an_unreadable_page_behind_an_uncut_value() {
    let (fs, t, f, at) = two_versions();
    let hooked = HookFs::over(&fs);
    let (path, page) = (t.path.clone(), (at / PAGE * PAGE) as u64);
    hooked.set_hook(move |e| match *e {
        Ev::Read {
            path: p,
            offset,
            len,
        } if p == path && offset < page + PAGE as u64 && page < offset + len as u64 => {
            Err(std::io::Error::from_raw_os_error(5))
        }
        _ => Ok(()),
    });
    let r = repair(hooked, dir(), &RepairOptions::new(opts(false))).unwrap();
    let value = [key(f.first - 1)].into();
    old_values_are_named(&fs, &r, &rows_of(&f), &value);
}
