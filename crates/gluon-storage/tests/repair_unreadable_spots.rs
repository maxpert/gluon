//! A page of a table that the device cannot read (`EIO`) costs a repair only
//! what is on that page.
//!
//! The yardstick is the same page overwritten with zeros: a repair of a store
//! with an unreadable page gives the same report as a repair of a store with a
//! zeroed one, and a store that reads the same. On top of that every key either
//! reads its value or is in the report ([`covered`]). Every page of a small
//! table is tried, in both value layouts, and every kind of page of a store
//! with three levels, a large value, range deletes and a dictionary.
//!
//! What still stops a repair, with nothing changed: a device that stops
//! reading, a table that does not read anywhere, an error that is not about
//! the spot, a failed write or sync, and a footer that does not read when the
//! manifest is rebuilt from the footers.

mod audit_util;
mod bg_util;
mod cc_util;
mod cd_util;
mod repair_util;
mod verify_util;

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gluon_storage::db::ValueLayout;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::manifest::{TableMeta, TableRd};
use gluon_storage::page::ObjectIdentity;
use gluon_storage::range_del::FragListBuilder;
use gluon_storage::repair::{RepairOptions, RepairReport, repair};
use gluon_storage::table2::{MemSink, Table2Builder, Table2Options, extended_bounds};
use gluon_storage::{Db, Options, Result};

use bg_util::{Ev, HookFs, is_table};
use repair_util::named::{DamageKind, damage};
use repair_util::{PAGE, TableInfo, arc, dir, fill, key, model, opts, rewrite, sim_tables};
use verify_util::{image, install_manifest, state, table_name};

const EIO: i32 = 5;
const ENXIO: i32 = 6;

type Values = BTreeMap<Vec<u8>, Option<Vec<u8>>>;

fn os(code: i32) -> io::Error {
    io::Error::from_raw_os_error(code)
}

/// Whether `e` reads any of `pages` of `path`.
fn touches(e: &Ev<'_>, path: &Path, pages: &[u32]) -> bool {
    matches!(*e, Ev::Read { path: p, offset, len } if p == path && pages.iter().any(|&q| {
        let at = u64::from(q) * PAGE;
        offset < at + PAGE && at < offset + len as u64
    }))
}

fn repair_opts(o: &Options, rebuild: bool) -> RepairOptions {
    let mut r = RepairOptions::new(o.clone());
    r.rebuild_manifest = rebuild;
    r
}

/// Repairs `fs` with `fault` before every file operation.
fn repair_with(
    fs: &SimFs,
    ro: &RepairOptions,
    fault: impl Fn(&Ev<'_>) -> io::Result<()> + Send + Sync + 'static,
) -> Result<RepairReport> {
    let hook = HookFs::over(fs);
    hook.set_hook(fault);
    repair(hook as Arc<dyn Fs>, dir(), ro)
}

/// `t` with `pages` zeroed.
fn zeroed(t: &TableInfo, pages: &[u32]) -> Vec<u8> {
    let mut b = t.bytes.clone();
    for &p in pages {
        let at = (u64::from(p) * PAGE) as usize;
        b[at..at + PAGE as usize].fill(0);
    }
    b
}

/// What the store reads for each key of `want`.
#[track_caller]
fn read(fs: &SimFs, o: &Options, want: &Values, ctx: &str) -> Values {
    let db = Db::open(arc(fs), dir(), o.clone()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let v = db.verify().unwrap_or_else(|e| panic!("{ctx}: verify: {e}"));
    assert!(v.is_clean(), "{ctx}: {}", verify_util::show(&v));
    want.keys()
        .map(|k| {
            let v = db.get(k).unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
            (k.clone(), v.map(|v| v.to_vec()))
        })
        .collect()
}

/// Every key of `want` that does not read its value in `got` is reported: in a
/// range, or, of those in none, as many as the values reported lost.
#[track_caller]
fn covered(r: &RepairReport, got: &Values, want: &Values, ctx: &str) {
    let unnamed: Vec<_> = want
        .iter()
        .filter(|(k, v)| got[*k] != **v)
        .map(|(k, _)| k)
        .filter(|k| !r.possible_resurrection.iter().any(|x| x.contains(k)))
        .collect();
    let values: u64 = r.tables.iter().map(|t| t.values_lost).sum();
    assert!(
        unnamed.len() as u64 <= values,
        "{ctx}: {} keys do not read and are in no range, {values} values reported lost; first {:?}",
        unnamed.len(),
        unnamed.first()
    );
}

/// `pages` of each table do not read: the same report and the same store as
/// with those pages zeroed, and every loss reported.
#[track_caller]
fn as_if_zeroed(
    base: &SimFs,
    o: &Options,
    bad: &[(&TableInfo, Vec<u32>)],
    rebuild: bool,
    want: &Values,
    ctx: &str,
) -> RepairReport {
    let ro = repair_opts(o, rebuild);
    let twin = base.fork();
    for (t, pages) in bad {
        rewrite(&twin, &t.path, &zeroed(t, pages));
    }
    let twin_report = repair(arc(&twin), dir(), &ro)
        .unwrap_or_else(|e| panic!("{ctx}: test bug: the zeroed twin: {e}"));

    let fs = base.fork();
    let paths: Vec<(PathBuf, Vec<u32>)> = bad
        .iter()
        .map(|(t, p)| (t.path.clone(), p.clone()))
        .collect();
    let r = repair_with(&fs, &ro, move |e| {
        match paths.iter().any(|(path, pages)| touches(e, path, pages)) {
            true => Err(os(EIO)),
            false => Ok(()),
        }
    })
    .unwrap_or_else(|e| panic!("{ctx}: repair: {e}"));
    assert_eq!(r, twin_report, "{ctx}: the report, and the zeroed twin's");
    let got = read(&fs, o, want, ctx);
    assert!(
        got == read(&twin, o, want, ctx),
        "{ctx}: reads other values than the zeroed twin"
    );
    covered(&r, &got, want, ctx);
    // The original is kept as it was.
    for (t, _) in bad {
        let tr = r.tables.iter().find(|x| x.number == t.meta.number);
        let name = tr.and_then(|x| x.lost_name.clone()).expect("a lost_name");
        let kept = fs.read_all(&dir().join("lost").join(name)).expect("lost/");
        assert!(kept == t.bytes, "{ctx}: the original in lost/");
    }
    r
}

// ───────────────────────────── a small store ─────────────────────────────

const KEYS: u64 = 400;

/// A table of more pages than repair reads at once, inline and out-of-line values, over a deeper
/// table that holds an older version of every third key.
fn small(layout: ValueLayout) -> (SimFs, Options, TableInfo, Values) {
    let mut o = opts();
    o.value_layout = layout;
    let fs = SimFs::new();
    let db = Db::open(arc(&fs), dir(), o.clone()).expect("open");
    for i in (0..KEYS).step_by(3) {
        db.put(&key(i), &fill(i + 10_000, 300)).expect("put");
    }
    db.compact_all().expect("compact_all");
    let mut want = Values::new();
    for i in 0..KEYS {
        let v = fill(i, [100, 700, 2_500, 1_500][(i % 4) as usize]);
        db.put(&key(i), &v).expect("put");
        want.insert(key(i), Some(v));
    }
    db.flush().expect("flush");
    db.close().expect("close");
    let t = sim_tables(&fs)
        .into_iter()
        .max_by_key(|t| t.footer.entries)
        .expect("a table");
    assert!(t.footer.key_pages >= 3 && t.pages() > 80, "test bug");
    (fs, o, t, want)
}

const LAYOUTS: [ValueLayout; 2] = [ValueLayout::Runs, ValueLayout::Interleaved { max_back: 4 }];

/// Key pages, value pages, the index, the filter and the footer.
#[test]
fn each_page_of_a_table_costs_what_a_zeroed_one_does() {
    for layout in LAYOUTS {
        let (fs, o, t, want) = small(layout);
        let mut whole = 0;
        for p in 0..t.pages() {
            let ctx = format!("{layout:?}, page {p} of {}", t.pages());
            let r = as_if_zeroed(&fs, &o, &[(&t, vec![p])], false, &want, &ctx);
            whole += u32::from(!r.lost());
            let kept: u64 = r.tables.iter().map(|x| x.entries_recovered).sum();
            assert!(kept > KEYS / 2, "{ctx}: only {kept} entries kept");
        }
        let after = t.pages() - t.footer.group_pages;
        assert!(
            whole >= after && whole < t.pages(),
            "{layout:?}: {whole} pages cost nothing, {after} lie after the key and value pages"
        );
    }
}

/// Several pages at once, neighbours and the first and last page too.
#[test]
fn many_unreadable_pages_cost_what_zeroed_ones_do() {
    for layout in LAYOUTS {
        let (fs, o, t, want) = small(layout);
        let last = t.pages() - 1;
        for pages in [
            vec![0, 1, 2],
            vec![0, last],
            (0..last).step_by(3).collect(),
            (5..t.footer.group_pages).collect(),
        ] {
            let ctx = format!("{layout:?}, pages {pages:?}");
            let r = as_if_zeroed(&fs, &o, &[(&t, pages)], false, &want, &ctx);
            assert!(r.lost(), "{ctx}: nothing reported lost");
        }
    }
}

/// A page that reads at first and then no longer, from each of its reads on:
/// what was checked of it once is not trusted after it is read again.
#[test]
fn a_page_that_goes_bad_during_the_repair_is_reported() {
    for layout in LAYOUTS {
        let (base, o, t, want) = small(layout);
        if layout == ValueLayout::Runs {
            // Every page is read once for its version and once for its
            // entries; a third time is a key page read again with its values.
            let reads = Arc::new(Mutex::new(Vec::new()));
            let (path, seen) = (t.path.clone(), Arc::clone(&reads));
            repair_with(&base.fork(), &repair_opts(&o, false), move |e| {
                if let Ev::Read { path: p, .. } = e
                    && **p == path
                {
                    let pages = (0..u32::MAX).take_while(|&q| u64::from(q) * PAGE < 1 << 20);
                    let hit: Vec<u32> = pages.filter(|&q| touches(e, &path, &[q])).collect();
                    seen.lock().unwrap().extend(hit);
                }
                Ok(())
            })
            .expect("a clean repair");
            let reads = reads.lock().unwrap();
            let thrice = |p: u32| reads.iter().filter(|&&q| q == p).count() >= 3;
            assert!(
                t.key_pages().iter().any(|&(p, _)| thrice(p)),
                "test bug: no key page is read again"
            );
        }
        for p in 0..t.pages() {
            for good in 1..5u64 {
                let ctx = format!("{layout:?}, page {p} reads {good} times");
                let fs = base.fork();
                let (path, n) = (t.path.clone(), AtomicU64::new(0));
                let r = repair_with(&fs, &repair_opts(&o, false), move |e| {
                    match touches(e, &path, &[p]) && n.fetch_add(1, Ordering::Relaxed) >= good {
                        true => Err(os(EIO)),
                        false => Ok(()),
                    }
                })
                .unwrap_or_else(|e| panic!("{ctx}: repair: {e}"));
                covered(&r, &read(&fs, &o, &want, &ctx), &want, &ctx);
            }
        }
    }
}

/// Two reads out of three fail: every page is read again until it reads, a
/// footer that names the store too, and nothing is lost.
#[test]
fn a_short_error_loses_nothing() {
    for layout in LAYOUTS {
        let (base, o, t, want) = small(layout);
        for rebuild in [false, true] {
            for p in (0..t.pages()).rev().step_by(4) {
                let ctx = format!("{layout:?}, page {p}, rebuild_manifest {rebuild}");
                let fs = base.fork();
                let (path, n) = (t.path.clone(), AtomicU64::new(0));
                let r = repair_with(&fs, &repair_opts(&o, rebuild), move |e| {
                    match touches(e, &path, &[p]) && n.fetch_add(1, Ordering::Relaxed) % 3 != 2 {
                        true => Err(os(EIO)),
                        false => Ok(()),
                    }
                })
                .unwrap_or_else(|e| panic!("{ctx}: repair: {e}"));
                assert!(!r.lost(), "{ctx}: {r:?}");
                assert!(read(&fs, &o, &want, &ctx) == want, "{ctx}: the reads");
            }
        }
    }
}

// ───────────────────────────── every kind of page ─────────────────────────────

/// Key page, value page, index, footer, filter, range deletes and the pages of
/// a large value, in a store of three levels and a log.
#[test]
fn each_kind_of_page_costs_what_a_zeroed_one_does() {
    let base = repair_util::fresh();
    let ts = sim_tables(&base);
    let want: Values = model().iter().map(|(&i, v)| (key(i), v.clone())).collect();
    for kind in [
        DamageKind::KeyPage,
        DamageKind::RunPage,
        DamageKind::IndexRoot,
        DamageKind::IndexPage,
        DamageKind::Footer,
        DamageKind::Filter,
        DamageKind::RangeDelPage,
        DamageKind::LargeDir,
        DamageKind::LargeSegment,
    ] {
        // Only to learn the page and what it holds.
        let d = damage(&base.fork(), &ts, kind);
        let at = d
            .table
            .bytes
            .iter()
            .zip(&d.damaged)
            .position(|(a, b)| a != b);
        let page = (at.expect("a changed byte") as u64 / PAGE) as u32;
        for rebuild in [false, true] {
            if rebuild && kind == DamageKind::Footer {
                continue;
            }
            let ctx = format!("{}, rebuild_manifest {rebuild}", d.what);
            let bad = [(&d.table, vec![page])];
            let r = as_if_zeroed(&base, &opts(), &bad, rebuild, &want, &ctx);
            assert_eq!(r.lost(), d.loses(), "{ctx}: lost()");
        }
    }
}

/// The values packed with the dictionary are lost, each in a range; the others
/// are kept.
#[test]
fn an_unreadable_dictionary_costs_the_values_that_need_it() {
    for layout in [ValueLayout::Runs, cc_util::ilv4()] {
        let fx = cc_util::packed_store(&cc_util::Spec::new(cc_util::Shape::L1, layout, true));
        let ctx = format!("{}: the dictionary", fx.what());
        let want: Values = fx.model.clone().into_iter().collect();
        let bad = [(&fx.table, vec![cc_util::dict_page(&fx)])];
        for rebuild in [false, true] {
            let r = as_if_zeroed(&fx.fs, &fx.opts, &bad, rebuild, &want, &ctx);
            let packed = fx.packed_keys();
            let tr = &r.tables[0];
            assert_eq!(
                tr.entries_recovered,
                cc_util::KEYS - packed.len() as u64,
                "{ctx}: every other entry"
            );
            for k in &packed {
                let named = tr.lost_ranges.iter().any(|x| x.contains(k));
                assert!(named, "{ctx}: {} is in no range", cc_util::show(k));
            }
        }
    }
}

// ───────────────────────────── range deletes, no footer ─────────────────────────────

/// A range delete: its bounds and its sequence.
type Del = (Vec<u8>, Vec<u8>, u64);

/// A store of a table with 300 ordinary keys and one older key at the start of
/// each of `dels`, under a table that holds only `dels`. That one is built
/// here, for its exact sequences, and added to the manifest.
fn only_range_deletes(dels: &[Del]) -> (SimFs, Options, TableInfo, Values) {
    let o = opts();
    let fs = SimFs::new();
    let db = Db::open(arc(&fs), dir(), o.clone()).expect("open");
    let mut want = Values::new();
    for i in 0..300 {
        db.put(&key(i), &fill(i, 100)).expect("put");
        want.insert(key(i), Some(fill(i, 100)));
    }
    // Below every delete's sequence, but the first one's.
    for (start, _, _) in &dels[1..] {
        db.put(start, b"deleted").expect("put");
        want.insert(start.clone(), None);
    }
    db.flush().expect("flush");
    db.close().expect("close");

    let mut st = state(&arc(&fs), dir());
    assert!(
        dels[1..].iter().all(|d| d.2 > st.last_seq),
        "test bug: a delete is older than its key"
    );
    let id = ObjectIdentity {
        store_uuid: st.identity.store_uuid,
        origin_shard: st.identity.origin_shard,
        object_id: st.next_file,
        nonce: 77,
    };
    let bytes = dels.iter().map(|d| d.0.len() + d.1.len()).sum();
    let mut l = FragListBuilder::with_capacity(dels.len(), dels.len(), bytes);
    for (start, end, seq) in dels {
        l.push(start, Some(end), &[*seq]).expect("push");
    }
    let mut b = Table2Builder::new(MemSink::default(), Table2Options::default(), id).expect("new");
    b.range_dels(Arc::new(l.finish())).expect("range_dels");
    let (sink, built) = b.finish().expect("finish");
    let rd = built.footer.rd.expect("a section");
    let (smallest, largest, bound_flags) =
        extended_bounds(&built.footer, built.range_dels.as_deref());
    let name = table_name(id.object_id);
    let mut f = fs.create(&dir().join(&name)).expect("create");
    f.append(sink.pages.as_flattened()).expect("append");
    f.sync().expect("sync");
    drop(f);
    fs.sync_dir(dir()).expect("sync_dir");
    st.levels[0].insert(
        0,
        TableMeta {
            number: id.object_id,
            size: u64::from(built.pages) * PAGE,
            smallest,
            largest,
            min_seq: 0,
            max_seq: 0,
            entries: 0,
            nonce: id.nonce,
            store_uuid: id.store_uuid,
            origin_shard: id.origin_shard,
            rd: Some(TableRd {
                bound_flags,
                fragments: rd.fragments,
                min_seq: rd.min_seq,
                max_seq: rd.max_seq,
                covered: 0,
            }),
        },
    );
    st.next_file += 1;
    st.last_seq = st.last_seq.max(rd.max_seq);
    install_manifest(&arc(&fs), dir(), st);
    let t = sim_tables(&fs)
        .into_iter()
        .find(|t| t.name == name)
        .expect("the table");
    assert!(
        t.rd_pages() == (0..t.pages() - 1) && t.pages() == 4,
        "test bug: {} pages, range deletes in {:?}",
        t.pages(),
        t.rd_pages()
    );
    (fs, o, t, want)
}

/// The footer and `lost` pages of the section of [`only_range_deletes`] are
/// bad: every ordinary key reads, and the report says that range deletes were
/// lost when `lost` is not empty.
#[track_caller]
fn no_delete_is_made_up(dels: &[Del], what: &str) {
    let (fs, o, t, want) = only_range_deletes(dels);
    for lost in [vec![], vec![0], vec![0, 1], vec![1]] {
        let ctx = format!("{what}, no footer, section pages {lost:?}");
        let bad: Vec<u32> = lost.iter().copied().chain([t.pages() - 1]).collect();
        // Also checks that each key reads as in `want` or is reported.
        let r = as_if_zeroed(&fs, &o, &[(&t, bad)], false, &want, &ctx);
        let tr = r.tables.iter().find(|x| x.number == t.meta.number);
        let tr = tr.expect("the table's report");
        assert_eq!(tr.range_dels_lost, !lost.is_empty(), "{ctx}: {r:?}");
        assert_eq!(r.lost(), !lost.is_empty(), "{ctx}: {r:?}");
        // So no ordinary key may have gone missing with a report.
        assert!(r.tables.iter().all(|x| x.values_lost == 0), "{ctx}: {r:?}");
        let ranges = &r.possible_resurrection;
        assert!(
            !(0..300).any(|i| ranges.iter().any(|x| x.contains(&key(i)))),
            "{ctx}: an ordinary key in a reported range: {ranges:?}"
        );
        assert_eq!(r.last_seq, t.footer.rd.expect("a section").max_seq, "{ctx}");
    }
}

/// The second page of this section starts inside a record, at bytes that
/// decode as a range delete of every key with a newer sequence than any.
#[test]
fn salvage_makes_up_no_range_delete_of_every_key() {
    let be = |i: u64| i.to_be_bytes().to_vec();
    let mut end = be(2);
    end.extend([1; 26]);
    let mut dels = vec![(be(1), end, 5)];
    dels.extend((1..400).map(|i| (be(10 * i), be(10 * i + 5), 1_000_000 + i)));
    no_delete_is_made_up(&dels, "8-byte keys");
}

/// The second page of this section starts inside a record, at bytes that
/// decode as a range delete with key text for its sequence, above the largest
/// one there can be: no manifest could be written after it.
#[test]
fn salvage_makes_up_no_impossible_sequence() {
    let text = |i: u64| format!("{i:048}").into_bytes();
    let dels: Vec<Del> = (0..100)
        .map(|i| (text(10 * i), text(10 * i + 5), 1_000 + i))
        .collect();
    no_delete_is_made_up(&dels, "48-byte text keys");
}

// ───────────────────────────── what still stops a repair ─────────────────────────────

/// The repair returns an error and leaves every file as it was. Returns the
/// error's text.
#[track_caller]
fn stops(
    base: &SimFs,
    ro: &RepairOptions,
    ctx: &str,
    fault: impl Fn(&Ev<'_>) -> io::Result<()> + Send + Sync + 'static,
) -> String {
    let fs = base.fork();
    let before = image(&fs, dir());
    let text = match repair_with(&fs, ro, fault) {
        Err(e) => e.to_string(),
        Ok(r) => panic!("{ctx}: repaired: {r:?}"),
    };
    assert!(image(&fs, dir()) == before, "{ctx}: a file changed");
    text
}

/// From one read of a table on, no table reads: with `EIO`, as for a bad
/// spot, or with the error of a device that is not there.
#[test]
fn a_device_that_stops_reading_stops_the_repair() {
    for layout in LAYOUTS {
        let (base, o, _, _) = small(layout);
        let ro = repair_opts(&o, false);
        let n = Arc::new(AtomicU64::new(0));
        let count = Arc::clone(&n);
        repair_with(&base.fork(), &ro, move |e| {
            if matches!(e, Ev::Read { path, .. } if is_table(path)) {
                count.fetch_add(1, Ordering::Relaxed);
            }
            Ok(())
        })
        .expect("a clean repair");
        let reads = n.load(Ordering::Relaxed);
        assert!(reads > 5, "test bug: {reads} reads");
        for from in 0..reads {
            for code in [EIO, ENXIO] {
                let ctx = format!("{layout:?}, error {code} from read {from} of {reads}");
                let n = AtomicU64::new(0);
                stops(&base, &ro, &ctx, move |e| match e {
                    Ev::Read { path, .. }
                        if is_table(path) && n.fetch_add(1, Ordering::Relaxed) >= from =>
                    {
                        Err(os(code))
                    }
                    _ => Ok(()),
                });
            }
        }
    }
}

#[test]
fn a_table_that_reads_nowhere_stops_the_repair() {
    let (base, o, t, _) = small(ValueLayout::Runs);
    let path = t.path.clone();
    let text = stops(
        &base,
        &repair_opts(&o, false),
        "no page",
        move |e| match e {
            Ev::Read { path: p, .. } if **p == path => Err(os(EIO)),
            _ => Ok(()),
        },
    );
    assert!(text.contains(&t.name), "the error names no file: {text}");
}

/// Only what a device says of a spot is one: any other error on a single page
/// stops the repair.
#[test]
fn another_error_on_one_page_stops_the_repair() {
    for layout in LAYOUTS {
        let (base, o, t, _) = small(layout);
        for p in [0, t.footer.group_pages - 1, t.pages() - 1] {
            let path = t.path.clone();
            let ctx = format!("{layout:?}, ENXIO on page {p}");
            let text = stops(
                &base,
                &repair_opts(&o, false),
                &ctx,
                move |e| match touches(e, &path, &[p]) {
                    true => Err(os(ENXIO)),
                    false => Ok(()),
                },
            );
            assert!(text.contains(&t.name), "{ctx}: names no file: {text}");
        }
    }
}

/// Rebuilt from the footers, a table without one would be left out whole.
#[test]
fn an_unreadable_footer_stops_a_repair_from_the_footers() {
    let (base, o, t, _) = small(ValueLayout::Runs);
    let (path, p) = (t.path.clone(), t.pages() - 1);
    let text = stops(
        &base,
        &repair_opts(&o, true),
        "the footer",
        move |e| match touches(e, &path, &[p]) {
            true => Err(os(EIO)),
            false => Ok(()),
        },
    );
    assert!(text.contains(&t.name), "the error names no file: {text}");
}

/// An output that is being written.
fn is_build(p: &Path) -> bool {
    let n = p.file_name().and_then(|n| n.to_str());
    n.is_some_and(|n| n.starts_with("build-"))
}

type Hit = fn(&Ev<'_>) -> bool;

/// `EIO` on a write or a sync is no bad spot, beside an unreadable key page
/// either. Every original table stays in place and the old store opens.
#[test]
fn a_failed_write_stops_the_repair() {
    let (base, o, t, want) = small(ValueLayout::Runs);
    let ro = repair_opts(&o, false);
    let of_output: [(&str, Hit); 3] = [
        ("create", |e| matches!(e, Ev::Create(p) if is_build(p))),
        (
            "append",
            |e| matches!(e, Ev::Append { path, .. } if is_build(path)),
        ),
        ("sync", |e| matches!(e, Ev::Sync(p) if is_build(p))),
    ];
    for (what, hit) in of_output {
        let path = t.path.clone();
        stops(&base, &ro, what, move |e| {
            match touches(e, &path, &[0]) || hit(e) {
                true => Err(os(EIO)),
                false => Ok(()),
            }
        });
    }
    // Later ones, up to the commit: files were added by then, none removed.
    let later: [(&str, Hit); 3] = [
        (
            "sync of the directory",
            |e| matches!(e, Ev::SyncDir(p) if *p == dir()),
        ),
        (
            "sync of an original",
            |e| matches!(e, Ev::SyncFile(p) if is_table(p)),
        ),
        (
            "write of the manifest",
            |e| matches!(e, Ev::Append { path, .. } if bg_util::is_manifest(path)),
        ),
    ];
    for (what, hit) in later {
        let fs = base.fork();
        let path = t.path.clone();
        let r = repair_with(&fs, &ro, move |e| match touches(e, &path, &[0]) || hit(e) {
            true => Err(os(EIO)),
            false => Ok(()),
        });
        assert!(r.is_err(), "{what}: repaired: {r:?}");
        let names: BTreeSet<String> = fs.list(dir()).expect("list").into_iter().collect();
        for x in sim_tables(&base) {
            assert!(names.contains(&x.name), "{what}: {} is gone", x.name);
            assert!(fs.read_all(&x.path).expect("read") == x.bytes, "{what}");
        }
        assert!(read(&fs, &o, &want, what) == want, "{what}: the old store");
    }
}
