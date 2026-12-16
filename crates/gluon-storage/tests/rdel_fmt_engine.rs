//! Slice 049a §4.7 and §4.3's exact charges
//! (`the design notes`): the engine reads
//! tag 8 tables (decision 5).
//!
//! The store (hand-built, `rdel_fmt_util::store`):
//! - L1: `A` (tag 7, `b000`..`b049`), `T` (tag 8, `m000`..`m049` with
//!   fragments `[c, d)` and `[m049\0, p000)`, so its extended end is
//!   exclusive at `C`'s smallest; decision 6, slice 049c), `C` (tag 7,
//!   `p000`..`p049`);
//! - L0: `E`, an entry-free tag 8 table `[f, g)`, between `A` and `T`.
//!
//! No fragment holds a point key, so no answer here depends on whether
//! the engine applies fragments (049d).
//!
//! - The store opens (read-write and read-only); `recover` returns the
//!   records unchanged, before and after an open and a close.
//! - Point reads, `multi_get`, and forward and reverse scans return the
//!   tables' entries; a scan across `E` returns the other tables'.
//! - Charges (`Db::table_charges`, `Db::memory_usage().metadata`): a
//!   flagged table charges the same table without a section, plus its raw
//!   section pages (Full only), plus `FragList::memory_bytes()`; a shell's
//!   `wanted` adds the raw pages and `FragList::column_bytes`; after a
//!   demotion and after a promotion.
//! - `Table2::implied_bytes <= resident_bytes()` for flagged tables.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_fmt_util;
mod rdel_util;

use gluon_storage::fs::SimFs;
use gluon_storage::manifest::{TableMeta, recover};
use gluon_storage::range_del::FragList;
use gluon_storage::table_cache::{TableCharge, TableForm};
use gluon_storage::{Db, IterOptions};
use gluon_sys::StagingSlots;

use g3a_util::*;
use rdel_fmt_util::section::{RdTable, rd_table};
use rdel_fmt_util::store::{self, Placed, Wal};
use rdel_fmt_util::{Frag, fr, rand_list, rand_model, seeds_or, show};

fn o() -> Table2Options {
    topts(cfg(0, 0, 75, 128, 2))
}

/// 50 keys `{p}000`..`{p}049`, sequences from `base`.
fn keys50(p: char, base: Seq) -> Model {
    let mut m = Model::default();
    for i in 0..50u64 {
        m.put(
            format!("{p}{i:03}").as_bytes(),
            base + i,
            Kind::Value,
            format!("{p}-value-{i}").as_bytes(),
        );
    }
    m
}

const A: u64 = 100;
const T: u64 = 101;
const C: u64 = 102;
const E: u64 = 103;
const LAST: Seq = 5000;

fn t_frags() -> Vec<Frag> {
    vec![
        fr(b"c", Some(b"d"), &[3000]),
        fr(b"m049\x00", Some(b"p000"), &[3002, 3001]),
    ]
}

fn e_frags() -> Vec<Frag> {
    vec![fr(b"f", Some(b"g"), &[3100])]
}

struct Fixture {
    fs: SimFs,
    tables: Vec<(u8, RdTable, TableMeta, bool)>,
}

/// The store of the module docs. With `flagged` false, `T` is written
/// without its fragments (tag 7) and `E` is left out: the charge baseline.
fn fixture(flagged: bool) -> Fixture {
    let (fs, ident) = store::base_store();
    let mk = |n: u64, m: &Model, f: &[Frag]| rd_table(m, &o(), store::table_id(&ident, n), f);
    let t_list_or_none = if flagged { t_frags() } else { Vec::new() };
    let mut tables = vec![
        (1u8, mk(A, &keys50('b', 100), &[])),
        (1, mk(T, &keys50('m', 2000), &t_list_or_none)),
        (1, mk(C, &keys50('p', 4000), &[])),
    ];
    if flagged {
        tables.push((0, mk(E, &Model::default(), &e_frags())));
    }
    let tables: Vec<(u8, RdTable, TableMeta, bool)> = tables
        .into_iter()
        .map(|(l, t)| {
            let m = t.meta();
            let tag8 = m.rd.is_some();
            (l, t, m, tag8)
        })
        .collect();
    for (_, t, _, _) in &tables {
        store::write_table(&fs, t.id.object_id, &t.pages);
    }
    let placed: Vec<Placed> = tables
        .iter()
        .map(|(l, _, m, tag8)| Placed {
            level: *l,
            meta: m.clone(),
            tag8: *tag8,
        })
        .collect();
    store::add_tables(&fs, &placed, &[], LAST, Wal::Empty(90));
    Fixture { fs, tables }
}

/// The newest value of every key of the fixture's tables.
fn all_live(f: &Fixture) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut v: Vec<(Vec<u8>, Vec<u8>)> = f
        .tables
        .iter()
        .flat_map(|(_, t, _, _)| {
            t.model
                .0
                .iter()
                .map(|(k, vs)| (k.clone(), vs.values().next().unwrap().1.clone()))
        })
        .collect();
    v.sort();
    v
}

fn scan(db: &Db, lo: Option<&[u8]>, hi: Option<&[u8]>, reverse: bool) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut io = IterOptions::default();
    io.lower_bound = lo;
    io.upper_bound = hi;
    let mut it = db.iter(io).unwrap_or_else(|e| panic!("iter: {e}"));
    let mut out = Vec::new();
    if reverse {
        it.seek_to_last().unwrap();
    } else {
        it.seek_to_first().unwrap();
    }
    while it.valid() {
        out.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
        if reverse {
            it.prev().unwrap_or_else(|e| panic!("prev: {e}"));
        } else {
            it.next().unwrap_or_else(|e| panic!("next: {e}"));
        }
    }
    if reverse {
        out.reverse();
    }
    out
}

/// The manifest's tables equal the fixture's records.
fn records_unchanged(f: &Fixture, ctx: &str) {
    let v = recover(&g3b_util::dynfs(&f.fs), store::dir()).unwrap_or_else(|e| panic!("{ctx}: {e}"));
    for (l, _, m, _) in &f.tables {
        let got = v
            .levels
            .get(usize::from(*l))
            .and_then(|lv| lv.iter().find(|t| t.number == m.number));
        assert_eq!(got, Some(m), "{ctx}: table {} at L{l}", m.number);
    }
}

/// §4.7: the store opens, read-write and read-only, Full and shells; the
/// records recover unchanged before and after; reads and scans return
/// the entries.
#[test]
fn the_engine_reads_tag8_tables() {
    let f = fixture(true);
    records_unchanged(&f, "before open");
    let live = all_live(&f);
    for (form, o) in [("Full", store::opts()), ("shell", store::shell_opts())] {
        for ro in [false, true] {
            let ctx = format!("{form}, read-only {ro}");
            let db = if ro {
                store::open_ro(&f.fs, o.clone())
            } else {
                store::open(&f.fs, o.clone())
            }
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
            for (k, v) in &live {
                assert_eq!(
                    db.get(k)
                        .unwrap_or_else(|e| panic!("{ctx}: get({}): {e}", show(k)))
                        .as_ref(),
                    Some(v),
                    "{ctx}: get({})",
                    show(k)
                );
            }
            for k in [
                &b"a"[..],
                b"c",
                b"f",
                b"f0",
                b"m049\x00",
                b"o",
                b"p050",
                b"zz",
            ] {
                assert_eq!(
                    db.get(k).unwrap(),
                    None,
                    "{ctx}: get({}) of an absent key",
                    show(k)
                );
            }
            let keys: Vec<&[u8]> = live
                .iter()
                .map(|(k, _)| k.as_slice())
                .chain([&b"f5"[..]])
                .collect();
            let got = db
                .multi_get(&keys)
                .unwrap_or_else(|e| panic!("{ctx}: multi_get: {e}"));
            for (i, k) in keys.iter().enumerate() {
                let want = live.get(i).map(|(_, v)| v.clone());
                assert_eq!(got[i], want, "{ctx}: multi_get({})", show(k));
            }
            assert!(scan(&db, None, None, false) == live, "{ctx}: forward scan");
            assert!(scan(&db, None, None, true) == live, "{ctx}: reverse scan");
            let across: Vec<_> = live
                .iter()
                .filter(|(k, _)| k.as_slice() >= b"b040" && k.as_slice() < b"m010")
                .cloned()
                .collect();
            assert!(
                scan(&db, Some(b"b040"), Some(b"m010"), false) == across,
                "{ctx}: a forward scan across the entry-free table"
            );
            assert!(
                scan(&db, Some(b"b040"), Some(b"m010"), true) == across,
                "{ctx}: a reverse scan across the entry-free table"
            );
            if !ro {
                db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
                records_unchanged(&f, &format!("{ctx}: after open and close"));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Charges
// ---------------------------------------------------------------------------

fn charge_of(db: &Db, n: u64) -> TableCharge {
    db.table_charges()
        .into_iter()
        .find(|c| c.number == n)
        .unwrap_or_else(|| panic!("table {n} has no charge (not loaded)"))
}

/// `T`'s decoded list's `memory_bytes`, its `column_bytes`, and its
/// section's raw bytes.
fn t_list(f: &Fixture) -> (u64, u64, u64) {
    let (_, t, _, _) = f
        .tables
        .iter()
        .find(|(_, t, _, _)| t.id.object_id == T)
        .unwrap();
    let tb = open_ok(&t.pages, t.id, scalar(), "T");
    let l = tb.range_dels().expect("T's list");
    let col = FragList::column_bytes(l.len() as u64, l.seq_count(), l.key_bytes());
    (
        l.memory_bytes(),
        col,
        u64::from(t.rd.end - t.rd.start) * PAGE_SIZE as u64,
    )
}

/// Loads table `T` (a read inside it) and returns its charge.
fn loaded(db: &Db) -> TableCharge {
    db.get(b"m010").unwrap();
    charge_of(db, T)
}

/// [`store::opts`] with a metadata share under which `T` loads Full but
/// unpinned, so that it can be demoted (slice 050 F4: a pinned table never
/// is). The limit is 4 × `T`'s Full charge less 1 (measured on a fork):
/// `T`'s own charge passes a quarter of it, and the pin reserve's
/// hundreds of MiB pass the rest; every table of the fixture still loads
/// Full, with room for `T`'s promotion and its `limit / 16`. Slice 058:
/// plus the page cache's staging slots (`StagingSlots`, `SLOTS` x
/// `SLOT_BYTES`), charged to metadata at open while the cache has a frame
/// arena (`block_cache_bytes > 0` and `wire_frames`), and their part of
/// the promotion margin: `limit / 16` is of the whole share, staging slots
/// included, so `ceil(staging / 15)` more leaves the promotion the room
/// `4 x charge - 1` left it before slice 058 (`L - L / 16 - staging >=
/// 15 (4c - 1) / 16`).
fn unpinned_opts(f: &Fixture) -> gluon_storage::Options {
    let db = store::open(&f.fs.fork(), store::opts()).unwrap();
    let c = loaded(&db);
    assert_eq!(c.form, TableForm::Full, "fixture: T loads Full by default");
    drop(db);
    let mut o = store::opts();
    let staging = if o.block_cache_bytes > 0 && o.wire_frames {
        (StagingSlots::SLOTS * StagingSlots::SLOT_BYTES) as u64
    } else {
        0
    };
    o.metadata_limit = Some(staging + staging.div_ceil(15) + 4 * c.charge - 1);
    o
}

/// §4.3, exact charges: Full and shell, after a demotion and a promotion.
#[test]
fn a_flagged_table_charges_its_list() {
    let flagged = fixture(true);
    let plain = fixture(false);
    let (mem, col, raw) = t_list(&flagged);

    // Full, unpinned (so that it can be demoted below).
    let dbf = store::open(&flagged.fs, unpinned_opts(&flagged)).unwrap();
    let dbp = store::open(&plain.fs, unpinned_opts(&plain)).unwrap();
    let (cf, cp) = (loaded(&dbf), loaded(&dbp));
    assert_eq!((cf.form, cp.form), (TableForm::Full, TableForm::Full));
    assert!(
        !cf.pinned && !cp.pinned,
        "fixture: T is unpinned (flagged {}, plain {})",
        cf.pinned,
        cp.pinned
    );
    assert_eq!(
        cf.charge,
        cp.charge + raw + mem,
        "Full: the unflagged charge + the raw section pages ({raw}) + memory_bytes ({mem})"
    );
    let meta_f = dbf.memory_usage().metadata.live;
    let meta_p = dbp.memory_usage().metadata.live;
    assert!(
        meta_f >= meta_p + raw + mem,
        "metadata.live counts the list: {meta_f} vs {meta_p}"
    );

    // Demoted: a shell keeps the list, not the raw pages.
    assert!(
        dbf.demote_table(T).unwrap() && dbp.demote_table(T).unwrap(),
        "demote T"
    );
    let (sf, sp) = (charge_of(&dbf, T), charge_of(&dbp, T));
    assert_eq!((sf.form, sp.form), (TableForm::Shell, TableForm::Shell));
    assert_eq!(
        sf.charge,
        sp.charge + mem,
        "a demoted shell: + memory_bytes ({mem})"
    );
    // A demotion learned the exact Full charge (slice 050 G).
    assert_eq!(
        sf.wanted, cf.charge,
        "a demoted shell wants its Full charge"
    );
    assert_eq!(sf.wanted, sp.wanted + raw + mem, "a demoted shell's wanted");

    // Promoted back.
    assert!(
        dbf.promote_table(T).unwrap() && dbp.promote_table(T).unwrap(),
        "promote T"
    );
    let (pf, pp) = (charge_of(&dbf, T), charge_of(&dbp, T));
    assert_eq!((pf.form, pp.form), (TableForm::Full, TableForm::Full));
    assert_eq!(pf.charge, pp.charge + raw + mem, "promoted: as Full");
    assert_eq!(
        pf.charge, cf.charge,
        "promoted: the Full charge of the first load"
    );
    drop((dbf, dbp));

    // Loaded as shells.
    let dbf = store::open(&flagged.fs, store::shell_opts()).unwrap();
    let dbp = store::open(&plain.fs, store::shell_opts()).unwrap();
    let (sf, sp) = (loaded(&dbf), loaded(&dbp));
    assert_eq!((sf.form, sp.form), (TableForm::Shell, TableForm::Shell));
    assert_eq!(
        sf.charge,
        sp.charge + mem,
        "a loaded shell: + memory_bytes ({mem})"
    );
    assert_eq!(
        sf.wanted,
        sp.wanted + raw + col,
        "a loaded shell's wanted (the footer's estimate): + the raw pages ({raw}) + \
         column_bytes ({col})"
    );

    // The entry-free table (L0, Full at open): its footer and list.
    let e = charge_of(&dbf, E);
    assert!(
        e.charge >= rdel_fmt_util::list(&e_frags()).memory_bytes(),
        "E charges its list"
    );
}

/// §4.3: `implied_bytes <= resident_bytes()` for flagged tables (random
/// lists, with entries and entry-free), and `implied_bytes` adds
/// `column_bytes` of the footer's totals.
#[test]
fn implied_bytes_bound_resident_bytes() {
    rdel_fmt_util::for_each_seed(
        "implied_bytes_bound_resident_bytes",
        &seeds_or(20),
        |seed| {
            let mut rng = SimRng::new(seed ^ 0x0004_9A1B);
            let frags = rand_list(&mut rng, 2000);
            let keys = if seed % 3 == 0 { 0 } else { 1 + rng.below(300) };
            let t = rd_table(&rand_model(seed, keys), &o(), ID, &frags);
            let tb = open_ok(&t.pages, ID, scalar(), "implied");
            let implied = Table2::implied_bytes(tb.footer(), t.n_pages());
            assert!(
                implied <= tb.resident_bytes(),
                "implied {implied} > resident {}",
                tb.resident_bytes()
            );
            let mut plain = tb.footer().clone();
            let rd = plain.rd.take().expect("flagged");
            let col =
                FragList::column_bytes(u64::from(rd.fragments), u64::from(rd.seqs), rd.key_bytes);
            assert_eq!(
                implied,
                Table2::implied_bytes(&plain, t.n_pages()) + col,
                "implied adds column_bytes"
            );
        },
    );
}
