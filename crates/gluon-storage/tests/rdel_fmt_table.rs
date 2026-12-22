//! The range-tombstone section round trip through the table builder and
//! reader.
//!
//! Per seed, a canonical list of 1 to 2,000 fragments (keys of 0 to 1,024
//! bytes, lists of 1 to 16 sequences) and 0 to 300 point keys (0: an
//! entry-free table):
//! - every SIMD level builds the reference encoder's bytes, page for page
//!   (`rdel_fmt_util::section`);
//! - the layout: `rd_pages = ceil(stream / 4,064)`, `used` 4,064 in every
//!   page but the last, `rd_first = filter_first + planes × ppp`,
//!   `index_first = rd_first + rd_pages`, the root at `pages − 2`; the
//!   footer's `rd` fields are the list's; the point fields describe the
//!   entries only;
//! - open Full: `range_dels()` equals the input; `extended_bounds` covers the
//!   entries and the fragments; every entry reads back through `get`,
//!   `get_value` and `Table2Iter` forward and reverse;
//! - open, shell (the engine with `metadata_limit` forcing shells, and
//!   Full): the same answers;
//! - two reads: `Table2::open` reads exactly twice (flagged, entry-free,
//!   unflagged); at the engine a Full load of a flagged table reads as many
//!   times as the unflagged one, and a flagged shell once more than an
//!   unflagged shell, that one read being exactly the section;
//! - builder rejects: a non-canonical list (`InvalidArgument`, the builder
//!   poisoned); `finish` with no entries and no list (`InvalidArgument`);
//! - an empty list is no list;
//! - entry-free tables find nothing and read nothing after the load.
//!
//! Table-level reads are raw (`Table2` does not apply fragments; the engine
//! does), so they assert on every entry. Engine-level fixtures keep fragments
//! off point keys.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod meta_util;
mod rdel_fmt_util;
mod rdel_util;

use std::sync::Arc;

use gluon_storage::IterOptions;
use gluon_storage::key::{MAX_SEQ, Seq};
use gluon_storage::range_del::{FragList, FragListBuilder};
use gluon_storage::table2::{FooterRd, extended_bounds};

use g3a_util::*;
use rdel_fmt_util::section::{
    USED_MAX, build_rd, extended, pages_for, rd_table, record_ends, stream,
};
use rdel_fmt_util::store::{self, Placed, Wal};
use rdel_fmt_util::{
    Frag, fr, frags_of, list, rand_list, rand_model, seeds, seeds_or, show, uncovering,
};

/// `(C, O, tie, S, R) = (0, 0, 75, 128, 2)`, 10 bits per key.
fn o() -> Table2Options {
    topts(cfg(0, 0, 75, 128, 2))
}

/// A random case of `seed`: the list and the point model.
fn case(seed: u64) -> (Vec<Frag>, Model) {
    let mut rng = SimRng::new(seed ^ 0x049A_7AB1);
    let frags = rand_list(&mut rng, 2000);
    let keys = match rng.below(4) {
        0 => 0,
        1 => 1 + rng.below(8),
        _ => rng.below(301),
    };
    (frags, rand_model(seed, keys))
}

/// Asserts `got` equals `want` page for page, naming the first difference.
#[track_caller]
fn same_pages(got: &[PageBuf], want: &[PageBuf], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: page count");
    for (p, (a, b)) in got.iter().zip(want).enumerate() {
        if let Some(at) = a.iter().zip(b.iter()).position(|(x, y)| x != y) {
            panic!(
                "{ctx}: page {p} of {} differs from the reference at byte {at:#05x}: got {:#04x}, \
                 want {:#04x}",
                want.len(),
                a[at],
                b[at]
            );
        }
    }
}

/// The footer's `rd` fields equal the list's totals.
#[track_caller]
fn check_rd_fields(rd: &FooterRd, l: &FragList, n_pages: u32, ctx: &str) {
    assert_eq!(
        (
            rd.pages,
            u64::from(rd.fragments),
            u64::from(rd.seqs),
            rd.min_seq,
            rd.max_seq,
            rd.key_bytes
        ),
        (
            n_pages,
            l.len() as u64,
            l.seq_count(),
            l.min_seq(),
            l.max_seq(),
            l.key_bytes()
        ),
        "{ctx}: footer rd fields (pages, fragments, seqs, min_seq, max_seq, key_bytes)"
    );
}

/// Every SIMD level builds the reference's bytes; the layout, the footer's
/// `rd` fields and the point fields; `Table2Meta::range_dels`.
#[test]
fn every_level_builds_the_reference_bytes() {
    rdel_fmt_util::for_each_seed("every_level_builds_the_reference_bytes", &seeds(), |seed| {
        let (frags, model) = case(seed);
        let want = rd_table(&model, &o(), ID, &frags);
        let s = stream(&frags);
        let n_rd = pages_for(s.len());
        let l = list(&frags);
        for k in levels() {
            let ctx = format!(
                "{} fragments, {} entries, level {}",
                frags.len(),
                model.len(),
                k.level()
            );
            let (pages, meta) = build_rd(&model, &frags, &o(), ID, k, &ctx);
            same_pages(&pages, &want.pages, &ctx);
            assert_eq!(meta.footer, want.footer, "{ctx}: Table2Meta::footer");
            let got = meta
                .range_dels
                .as_ref()
                .expect("Table2Meta::range_dels is Some");
            assert!(
                **got == l,
                "{ctx}: Table2Meta::range_dels is the input list"
            );
        }

        // Layout: the section sits between the filter and the index.
        let f = &want.footer;
        let rd = f.rd.expect("flagged");
        assert_eq!(rd.pages, n_rd, "rd_pages = ceil(stream / 4,064)");
        check_rd_fields(&rd, &l, n_rd, "reference");
        let rd_first = f.filter_first + u32::from(f.filter_planes) * f.filter_pages_per_plane;
        assert_eq!(
            want.rd.start, rd_first,
            "rd_first = filter_first + planes x ppp"
        );
        assert_eq!(
            f.index_first,
            rd_first + n_rd,
            "index_first = rd_first + rd_pages"
        );
        for (i, p) in want.rd.clone().enumerate() {
            let used = le32(&want.pages[p as usize], 0) as usize;
            let last = i as u32 + 1 == n_rd;
            if last {
                assert_eq!(used, s.len() - USED_MAX * i, "the last page's used");
            } else {
                assert_eq!(used, USED_MAX, "page {i}'s used");
            }
        }
        if model.is_empty() {
            assert_eq!(
                want.n_pages(),
                n_rd + 1,
                "entry-free: the section and the footer"
            );
            assert_eq!((f.index_pages, f.index_root, f.entries), (0, 0, 0));
        } else {
            assert_eq!(
                f.index_root,
                want.n_pages() - 2,
                "the root is page pages - 2"
            );
            // The point fields describe the entries only.
            let plain = rd_table(&model, &o(), ID, &[]).footer;
            assert_eq!(
                (
                    &f.smallest,
                    &f.largest,
                    f.min_seq,
                    f.max_seq,
                    f.entries,
                    f.distinct_keys,
                    f.tombstones
                ),
                (
                    &plain.smallest,
                    &plain.largest,
                    plain.min_seq,
                    plain.max_seq,
                    plain.entries,
                    plain.distinct_keys,
                    plain.tombstones
                ),
                "the point fields ignore the fragments"
            );
        }
    });
}

/// Every entry of `model` through the iterator, forward and reverse, and
/// the point reads (`get`, `get_value`) of g3a.
fn reads_every_entry(t: &Table2, model: &Model, ctx: &str) {
    point_reads_against_model(t, model).unwrap_or_else(|e| panic!("{ctx}: point reads: {e}"));
    let want: Vec<Owned> = model
        .entries()
        .into_iter()
        .map(|e| (e.key, e.seq, e.kind, e.value))
        .collect();
    let fwd = scan_all(t).unwrap_or_else(|e| panic!("{ctx}: forward scan: {e}"));
    assert!(
        fwd == want,
        "{ctx}: forward scan ({} entries, want {})",
        fwd.len(),
        want.len()
    );
    let mut it = t.iter();
    it.seek_to_last().unwrap();
    let mut rev = Vec::new();
    while let Some(e) = it
        .prev()
        .unwrap_or_else(|e| panic!("{ctx}: reverse scan: {e}"))
    {
        rev.push((e.key.to_vec(), e.seq, kind_of(e.kind), e.value.to_vec()));
    }
    rev.reverse();
    assert!(rev == want, "{ctx}: reverse scan ({} entries)", rev.len());
}

/// Open Full: `range_dels()` is the input list fragment by fragment;
/// `extended_bounds` covers the entries and the fragments; every entry reads
/// back.
#[test]
fn full_open_reads_the_list_and_every_entry() {
    rdel_fmt_util::for_each_seed(
        "full_open_reads_the_list_and_every_entry",
        &seeds(),
        |seed| {
            let (frags, model) = case(seed);
            let t = rd_table(&model, &o(), ID, &frags);
            for k in levels() {
                let ctx = format!("level {}", k.level());
                let tb = open_ok(&t.pages, ID, k, &ctx);
                let got = tb
                    .range_dels()
                    .unwrap_or_else(|| panic!("{ctx}: range_dels() is None"));
                rdel_util::assert_frags_eq(&ctx, &frags_of(got), &frags);
                assert!(got.is_canonical(), "{ctx}: the decoded list is canonical");
                assert_eq!(
                    extended_bounds(tb.footer(), Some(got)),
                    t.extended(),
                    "{ctx}: extended_bounds"
                );
                reads_every_entry(&tb, &model, &ctx);
            }
        },
    );
}

/// A model of the keys `ks`, one value each at 100 + i.
fn keys_model(ks: &[&[u8]]) -> Model {
    let mut m = Model::default();
    for (i, k) in ks.iter().enumerate() {
        m.put(k, 100 + i as Seq, Kind::Value, b"v");
    }
    m
}

/// The three cases of the extended largest (inclusive, exclusive, unbounded),
/// with a last fragment that ends exactly at the largest key among them, and
/// the extended smallest; `extended_bounds` without a list is the point
/// bounds. `(what, entries, fragments, (smallest, largest, bound_flags))`.
type BoundsCase<'a> = (&'a str, &'a Model, Vec<Frag>, (&'a [u8], &'a [u8], u8));

#[test]
fn extended_bounds_follow_the_three_cases() {
    let m = keys_model(&[b"c", b"m"]);
    let cases: Vec<BoundsCase> = vec![
        (
            "unbounded last",
            &m,
            vec![fr(b"d", None, &[9])],
            (b"c", b"", 2),
        ),
        (
            "e > p",
            &m,
            vec![fr(b"d", Some(b"n"), &[9])],
            (b"c", b"n", 1),
        ),
        (
            "e = p: the fragment does not hold p",
            &m,
            vec![fr(b"d", Some(b"m"), &[9])],
            (b"c", b"m", 0),
        ),
        (
            "e < p",
            &m,
            vec![fr(b"d", Some(b"e"), &[9])],
            (b"c", b"m", 0),
        ),
        (
            "a first start below the points",
            &m,
            vec![fr(b"a", Some(b"b"), &[9])],
            (b"a", b"m", 0),
        ),
        (
            "an empty first start",
            &m,
            vec![fr(b"", Some(b"z"), &[9])],
            (b"", b"z", 1),
        ),
    ];
    let empty = Model::default();
    let mut all = cases;
    all.push((
        "entry-free, bounded",
        &empty,
        vec![fr(b"q", Some(b"r"), &[5])],
        (b"q", b"r", 1),
    ));
    all.push((
        "entry-free, unbounded",
        &empty,
        vec![fr(b"q", None, &[5])],
        (b"q", b"", 2),
    ));
    for (what, model, frags, (s, l, flags)) in all {
        let pts = (!model.is_empty()).then_some((&b"c"[..], &b"m"[..]));
        assert_eq!(
            extended(pts, &frags),
            (s.to_vec(), l.to_vec(), flags),
            "test bug: the reference's {what}"
        );
        let t = rd_table(model, &o(), ID, &frags);
        let tb = open_ok(&t.pages, ID, scalar(), what);
        let got = extended_bounds(tb.footer(), tb.range_dels().map(|a| &**a));
        assert_eq!(got, (s.to_vec(), l.to_vec(), flags), "{what}");
    }
    let t = rd_table(&m, &o(), ID, &[]);
    let tb = open_ok(&t.pages, ID, scalar(), "no list");
    assert!(tb.range_dels().is_none(), "an unflagged table has no list");
    assert_eq!(
        extended_bounds(tb.footer(), None),
        (b"c".to_vec(), b"m".to_vec(), 0),
        "no list: the point bounds, inclusive"
    );
}

/// A record may cross a page boundary; the reader joins the pages.
#[test]
fn records_crossing_pages_read_back() {
    let frags: Vec<Frag> = (0..5u8)
        .map(|i| {
            let mut s = vec![b'a' + i; 1000];
            let e = {
                s[999] = 0;
                let mut e = s.clone();
                e[999] = 1;
                e
            };
            fr(&s, Some(&e), &[50 + u64::from(i)])
        })
        .collect();
    let ends = record_ends(&frags);
    assert_eq!(*ends.last().unwrap(), 10_065);
    assert!(
        !ends.contains(&4064) && !ends.contains(&8128),
        "records cross both boundaries"
    );
    for model in [rdel_fmt_util::e200(), Model::default()] {
        let t = rd_table(&model, &o(), ID, &frags);
        assert_eq!(t.rd.len(), 3, "three section pages");
        let tb = open_ok(&t.pages, ID, scalar(), "span");
        rdel_util::assert_frags_eq("span", &frags_of(tb.range_dels().unwrap()), &frags);
    }
}

/// `Table2::open` reads exactly twice: with a section and entries, entry-free,
/// and without a section.
#[test]
fn table_open_is_two_reads() {
    let (frags, model) = case(7);
    let model = if model.is_empty() {
        rdel_fmt_util::e200()
    } else {
        model
    };
    for (what, m, f) in [
        ("flagged", &model, &frags[..]),
        ("entry-free", &Model::default(), &frags[..]),
        ("unflagged", &model, &[][..]),
    ] {
        let t = rd_table(m, &o(), ID, f);
        let (fs, p) = fs_with(&t.pages, &t.id);
        let c = CountFs::new(fs);
        let tb = Table2::open(&c.arc(), &p, t.n_pages(), t.id)
            .unwrap_or_else(|e| panic!("{what}: open: {e}"));
        assert_eq!(
            c.reads.get(),
            2,
            "{what}: Table2::open reads {:?}",
            c.reads.log()
        );
        assert_eq!(tb.range_dels().is_some(), !f.is_empty(), "{what}");
    }
}

/// A non-canonical list (touching fragments with equal lists) is
/// `InvalidArgument`, and the builder is poisoned: `finish` fails too.
#[test]
fn builder_refuses_a_non_canonical_list() {
    let bad = vec![fr(b"a", Some(b"b"), &[5, 4]), fr(b"b", Some(b"c"), &[5, 4])];
    let l = list(&bad);
    assert!(!l.is_canonical(), "test bug: the list is canonical");
    for model in [rdel_fmt_util::e200(), Model::default()] {
        let mut b = Table2Builder::new(MemSink::default(), o(), ID).unwrap();
        for e in model.entries() {
            b.add(&e.key, e.seq, e.kind, &e.value).unwrap();
        }
        match b.range_dels(Arc::new(l.clone())) {
            Err(Error::InvalidArgument(_)) => {}
            other => panic!("a non-canonical list: expected InvalidArgument, got {other:?}"),
        }
        assert!(
            b.finish().is_err(),
            "the builder is poisoned after a refused list"
        );
    }
}

/// `finish` with no entries and no list is `InvalidArgument`, also after an
/// empty list.
#[test]
fn finish_with_nothing_is_invalid_argument() {
    let b = Table2Builder::new(MemSink::default(), o(), ID).unwrap();
    assert!(
        matches!(b.finish(), Err(Error::InvalidArgument(_))),
        "no entries, no list"
    );
    let mut b = Table2Builder::new(MemSink::default(), o(), ID).unwrap();
    b.range_dels(Arc::new(FragListBuilder::with_capacity(0, 0, 0).finish()))
        .unwrap_or_else(|e| panic!("an empty list is accepted: {e}"));
    assert!(
        matches!(b.finish(), Err(Error::InvalidArgument(_))),
        "no entries, an empty list"
    );
}

/// An empty list is no list: the bytes equal a build without `range_dels`, and
/// `range_dels` is `None` in the meta and at open.
#[test]
fn an_empty_list_is_no_list() {
    let model = rdel_fmt_util::e200();
    for k in levels() {
        let (plain, _) = build_rd(&model, &[], &o(), ID, k, "plain");
        let mut b = Table2Builder::with_kernels(MemSink::default(), o(), ID, k).unwrap();
        for e in model.entries() {
            b.add(&e.key, e.seq, e.kind, &e.value).unwrap();
        }
        b.range_dels(Arc::new(FragListBuilder::with_capacity(0, 0, 0).finish()))
            .unwrap_or_else(|e| panic!("an empty list: {e}"));
        let (sink, meta) = b.finish().unwrap();
        same_pages(&sink.pages, &plain, "an empty list");
        assert!(
            meta.range_dels.is_none(),
            "Table2Meta::range_dels of an empty list"
        );
        assert!(meta.footer.rd.is_none(), "the flag is clear");
        let tb = open_ok(&sink.pages, ID, k, "an empty list");
        assert!(tb.range_dels().is_none());
    }
}

/// An entry-free table: `get`, `get_value` and every `Table2Iter` call
/// (`seek`, `seek_for_prev`, a fresh `next` as `seek_to_first`,
/// `seek_to_last`, `next`, `prev`) find nothing, and the table reads nothing
/// after the open.
#[test]
fn entry_free_table_finds_nothing_and_reads_nothing() {
    let frags = vec![fr(b"", Some(b"m"), &[7]), fr(b"x", Some(b"z"), &[9, 3])];
    let t = rd_table(&Model::default(), &o(), ID, &frags);
    for k in levels() {
        let ctx = format!("level {}", k.level());
        let (fs, p) = fs_with(&t.pages, &t.id);
        let c = CountFs::new(fs);
        let tb = Table2::open_with_kernels(&c.arc(), &p, t.n_pages(), t.id, k)
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        let after_open = c.reads.get();
        let mut cache = PageCache::new();
        let mut out = Vec::new();
        for key in [&b""[..], b"a", b"m", b"y", b"zz", &[0xFF; 1024][..]] {
            for snap in [1, 8, MAX_SEQ] {
                let g = tb
                    .get(key, snap, &mut cache)
                    .unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
                assert!(g.is_none(), "{ctx}: get({}) found an entry", show(key));
                let g = tb
                    .get_value(key, snap, &mut cache, &mut out)
                    .unwrap_or_else(|e| panic!("{ctx}: get_value: {e}"));
                assert!(
                    g.is_none(),
                    "{ctx}: get_value({}) found an entry",
                    show(key)
                );
            }
            let mut it = tb.iter();
            it.seek(key).unwrap();
            assert!(
                it.next().unwrap().is_none(),
                "{ctx}: seek({}) then next",
                show(key)
            );
            assert!(it.prev().unwrap().is_none(), "{ctx}: prev after seek");
            let mut it = tb.iter();
            it.seek_for_prev(key).unwrap();
            assert!(
                it.prev().unwrap().is_none(),
                "{ctx}: seek_for_prev({})",
                show(key)
            );
            assert!(
                it.next().unwrap().is_none(),
                "{ctx}: next after seek_for_prev"
            );
        }
        let mut it = tb.iter();
        assert!(
            it.next().unwrap().is_none(),
            "{ctx}: a fresh next (seek_to_first)"
        );
        let mut it = tb.iter();
        it.seek_to_last().unwrap();
        assert!(
            it.prev().unwrap().is_none(),
            "{ctx}: seek_to_last then prev"
        );
        assert!(
            it.next().unwrap().is_none(),
            "{ctx}: seek_to_last then next"
        );
        assert_eq!(
            c.reads.get(),
            after_open,
            "{ctx}: reads after the open: {:?}",
            c.reads.log()
        );
        assert!(tb.range_dels().is_some(), "{ctx}: the list");
    }
}

// ---------------------------------------------------------------------------
// The engine: Full and shell forms, and their reads.
// ---------------------------------------------------------------------------

/// Sequences near `MAX_SEQ` moved down (order kept), so the store's last
/// sequence leaves room for writes.
fn low_seqs(frags: &[Frag]) -> Vec<Frag> {
    frags
        .iter()
        .map(|f| Frag {
            seqs: f
                .seqs
                .iter()
                .map(|&s| {
                    if s > 1 << 40 {
                        s - (MAX_SEQ - (1 << 31))
                    } else {
                        s
                    }
                })
                .collect(),
            ..f.clone()
        })
        .collect()
}

/// A store holding, at L1, the table of `model` and `frags` (fragments
/// kept off the point keys) as table 100, and the reference table.
fn engine_store(
    model: &Model,
    frags: &[Frag],
) -> (gluon_storage::fs::SimFs, rdel_fmt_util::section::RdTable) {
    let (fs, ident) = store::base_store();
    let t = rd_table(model, &o(), store::table_id(&ident, 100), frags);
    store::write_table(&fs, 100, &t.pages);
    let meta = t.meta();
    let last = meta.max_seq.max(meta.rd.map_or(0, |r| r.max_seq)).max(1);
    let tag8 = meta.rd.is_some();
    store::add_tables(
        &fs,
        &[Placed {
            level: 1,
            meta,
            tag8,
        }],
        &[],
        last,
        Wal::Empty(90),
    );
    (fs, t)
}

/// The model's newest visible value of every key (`None`: a tombstone).
fn latest(model: &Model) -> Vec<(Vec<u8>, Option<Vec<u8>>)> {
    model
        .0
        .iter()
        .map(|(k, vs)| {
            let (kind, v) = vs.values().next().unwrap();
            (k.clone(), (*kind == Kind::Value).then(|| v.clone()))
        })
        .collect()
}

/// Shell and Full tables at the engine: every point read, and a forward and a
/// reverse scan, give the model's answers.
#[test]
fn engine_full_and_shell_read_the_same_answers() {
    rdel_fmt_util::for_each_seed(
        "engine_full_and_shell_read_the_same_answers",
        &seeds_or(10),
        |seed| {
            let (frags, model) = case(seed);
            let model = if model.is_empty() {
                rand_model(seed, 50)
            } else {
                model
            };
            let frags = low_seqs(&uncovering(&frags, &model));
            let (fs, _) = engine_store(&model, &frags);
            let want = latest(&model);
            let live: Vec<(Vec<u8>, Vec<u8>)> = want
                .iter()
                .filter_map(|(k, v)| v.clone().map(|v| (k.clone(), v)))
                .collect();
            for (form, o) in [("Full", store::opts()), ("shell", store::shell_opts())] {
                let db = store::open(&fs, o).unwrap_or_else(|e| panic!("{form}: open: {e}"));
                for (k, v) in &want {
                    let got = db
                        .get(k)
                        .unwrap_or_else(|e| panic!("{form}: get({}): {e}", show(k)));
                    assert_eq!(&got, v, "{form}: get({})", show(k));
                }
                // The form the gets read, checked before the scans, which
                // may evict a shell.
                if form == "shell" {
                    let ch = db.table_charges();
                    let c = ch
                        .iter()
                        .find(|c| c.number == 100)
                        .expect("table 100 is loaded");
                    assert_eq!(
                        c.form,
                        gluon_storage::table_cache::TableForm::Shell,
                        "the shell form"
                    );
                }
                let mut it = db.iter(IterOptions::default()).unwrap();
                it.seek_to_first().unwrap();
                let mut fwd = Vec::new();
                while it.valid() {
                    fwd.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
                    it.next().unwrap();
                }
                assert!(
                    fwd == live,
                    "{form}: forward scan ({} of {})",
                    fwd.len(),
                    live.len()
                );
                it.seek_to_last().unwrap();
                let mut rev = Vec::new();
                while it.valid() {
                    rev.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
                    it.prev().unwrap();
                }
                rev.reverse();
                assert!(rev == live, "{form}: reverse scan");
            }
        },
    );
}

/// The reads of table 100 from before `Db::open`, which loads it, through the
/// first `get` of `key`.
fn first_load_reads(
    fs: &gluon_storage::fs::SimFs,
    o: gluon_storage::Options,
    key: &[u8],
) -> Vec<meta_util::Read> {
    let log = meta_util::LogFs::over(g3b_util::dynfs(fs));
    log.set_logging(true);
    let m = log.mark();
    let db = store::open_on(log.arc(), o).unwrap_or_else(|e| panic!("open: {e}"));
    db.get(key).unwrap_or_else(|e| panic!("get: {e}"));
    log.since(m)
        .into_iter()
        .filter(|r| r.table == 100)
        .collect()
}

/// Reads at the engine: a Full load of a table with a section reads as often
/// as one without; a shell with a section reads once more than one without,
/// and that read is exactly `[rd_first, index_first)`.
#[test]
fn engine_loads_read_the_section_in_one_read() {
    let model = rdel_fmt_util::e200();
    let frags = vec![
        fr(b"a", Some(b"c"), &[900, 500, 100]),
        fr(b"k0050\x00", Some(b"k0051"), &[2100]),
        fr(b"zz", None, &[2300]),
    ];
    let (flag_fs, t) = engine_store(&model, &frags);
    let (plain_fs, _) = engine_store(&model, &[]);
    let sec = (
        u64::from(t.rd.start) * 4096,
        u64::from(t.rd.end - t.rd.start) * 4096,
    );
    let tail = (u64::from(t.n_pages() - 2) * 4096, 2 * 4096);
    for key in [&b"k0010"[..], b"k0199"] {
        let full_f = first_load_reads(&flag_fs, store::opts(), key);
        let full_p = first_load_reads(&plain_fs, store::opts(), key);
        assert_eq!(
            full_f.len(),
            full_p.len(),
            "a Full load of a flagged table reads as often as the unflagged one: {full_f:?} vs \
             {full_p:?}"
        );
        let shell_f = first_load_reads(&flag_fs, store::shell_opts(), key);
        let shell_p = first_load_reads(&plain_fs, store::shell_opts(), key);
        assert_eq!(
            shell_f.len(),
            shell_p.len() + 1,
            "a flagged shell reads once more than an unflagged shell: {shell_f:?} vs {shell_p:?}"
        );
        let touch: Vec<_> = shell_f
            .iter()
            .filter(|r| r.offset < sec.0 + sec.1 && r.offset + r.len > sec.0)
            .map(|r| (r.offset, r.len))
            .collect();
        assert_eq!(
            touch,
            vec![sec],
            "the shell reads the section in exactly one read"
        );
        assert_eq!(
            shell_f.iter().filter(|r| (r.offset, r.len) == tail).count(),
            1,
            "one 8 KiB tail read"
        );
    }
}
