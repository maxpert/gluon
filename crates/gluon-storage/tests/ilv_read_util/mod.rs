//! Support for the interleaved-table read tests: stores holding interleaved (ILV)
//! tables, written by the engine under `value_layout: Interleaved`, read back
//! through `Db` against a `BTreeMap` model, and located page by page with the
//! reference reader of `ilv_util::ref_read`. Binaries that include this module
//! also include `verify_util` and `audit_util`.

#![allow(dead_code, unused_imports)]

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, IterOptions, Options, Snapshot, WriteBatch};

pub use crate::ilv_util::*;
use crate::verify_util::{self, TableInfo};

pub type Model = BTreeMap<Vec<u8>, Vec<u8>>;

/// The store's options: `Inline` background, `tie_min_fill` 0 (the tie
/// lever of `ilv_util::gkey`), one flush = one table, no reserve file.
pub fn opts(layout: ValueLayout) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 8 << 20;
    o.wal_segment_bytes = 4 << 20;
    o.table_bytes = 4 << 20;
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 16;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o.tie_min_fill = 0;
    o.value_layout = layout;
    o
}

pub fn ilv(max_back: u8) -> ValueLayout {
    ValueLayout::Interleaved { max_back }
}

pub fn open(fs: &SimFs, o: Options) -> gluon_storage::Result<Db> {
    Db::open(verify_util::arc(fs), verify_util::dir(), o)
}

/// Whether a table's footer has `ILV_TABLE`.
pub fn is_ilv(t: &TableInfo) -> bool {
    let f = &t.bytes[t.bytes.len() - PAGE..];
    u32::from_le_bytes(f[0x0C..0x10].try_into().unwrap()) & 2 != 0
}

/// The table's pages.
pub fn pages_of(t: &TableInfo) -> Vec<PageBuf> {
    t.bytes
        .chunks(PAGE)
        .map(|c| c.try_into().unwrap())
        .collect()
}

/// `ref_read` of a store table (under its identity's seed).
#[track_caller]
pub fn read_table(t: &TableInfo, max_back: Option<u32>) -> Read {
    ref_read(&pages_of(t), t.identity().seed(), max_back)
        .unwrap_or_else(|e| panic!("{}: the reference reader refuses it: {e}", t.name))
}

pub fn table_files(fs: &SimFs) -> BTreeSet<String> {
    fs.list(verify_util::dir())
        .unwrap_or_default()
        .into_iter()
        .filter(|n| n.ends_with(".gtb"))
        .collect()
}

// ───────────────────────────── the boundary fixture ─────────────────────────────

/// The boundary fixture's groups (`max_back` 4), as the engine lays them
/// out when it flushes them as one table:
///
/// ```text
/// K0 p0   5,000 B (G0 e00): pages 1, 2; page 2 partial at 904
/// K1 p3   inline only: between page 2 and its next user
/// K2 p4   600 B (G2 e03): carried page 2, d 2
/// K3 p5   600 B (G3 e05): carried page 2, d 3
/// K4 p6   3,000 B (G4 e00): carried page 2, d 4, own page 7 (ends at 1,008)
/// K5 p8   inline only
/// K6 p9   2,000 B (G6 e15): carried page 7, d 2; page 7 padded at table end
/// ```
///
/// Page 2 is shared by K0, K2, K3 and K4; page 7 by K4 and K6.
pub fn boundary_ins() -> Vec<In> {
    groups(
        &[
            vec![(0, 5000)],
            vec![],
            vec![(3, 600)],
            vec![(5, 600)],
            vec![(0, 3000)],
            vec![],
            vec![(15, 2000)],
        ],
        0x114_0001,
    )
}

/// A closed store holding the boundary fixture as one L0 table, flushed
/// under `Interleaved { max_back: 4 }`, and its model.
pub fn boundary_store() -> (SimFs, Model) {
    // The layout the reference writer gives these entries under the
    // store's numbers ((C, O) = (512, 0), tie 0, S 128, R 2, max_back 4).
    let t = ref_ilv(&boundary_ins(), &RefCfg::new(0, 4));
    let kp: Vec<u32> = t.key_specs.iter().map(|s| s.page_no).collect();
    assert_eq!(
        kp,
        vec![0, 3, 4, 5, 6, 8, 9],
        "fixture (reference): key pages"
    );
    assert_eq!(
        t.covering(2),
        vec![0, 4, 5, 6],
        "fixture (reference): page 2"
    );
    assert_eq!(t.covering(7), vec![6, 9], "fixture (reference): page 7");
    let fs = SimFs::new();
    let db = open(&fs, opts(ilv(4))).expect("fixture: open");
    let mut model = Model::new();
    let mut b = WriteBatch::new();
    for e in boundary_ins() {
        b.put(&e.key, &e.value);
        model.insert(e.key, e.value);
    }
    db.write(&b, true).expect("fixture: write");
    db.flush().expect("fixture: flush");
    db.close().expect("fixture: close");
    let ts = verify_util::sim_tables(&fs);
    assert_eq!(ts.len(), 1, "fixture: one table");
    assert!(
        is_ilv(&ts[0]),
        "fixture: a flush under Interleaved writes an ILV table"
    );
    let r = read_table(&ts[0], Some(4));
    let pages: Vec<u32> = r.keys.iter().map(|k| k.page).collect();
    assert_eq!(pages, vec![0, 3, 4, 5, 6, 8, 9], "fixture: key pages");
    assert_eq!(
        r.covering[&2],
        vec![0, 4, 5, 6],
        "fixture: page 2's covering key pages"
    );
    assert_eq!(
        r.covering[&7],
        vec![6, 9],
        "fixture: page 7's covering key pages"
    );
    (fs, model)
}

// ───────────────────────────── reads against the model ─────────────────────────────

fn show(k: &[u8]) -> String {
    String::from_utf8_lossy(k).into_owned()
}

fn collect_fwd(
    it: &mut gluon_storage::DbIter<'_>,
) -> gluon_storage::Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let mut out = Vec::new();
    while it.valid() {
        out.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
        it.next()?;
    }
    Ok(out)
}

fn collect_rev(
    it: &mut gluon_storage::DbIter<'_>,
) -> gluon_storage::Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let mut out = Vec::new();
    while it.valid() {
        out.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
        it.prev()?;
    }
    Ok(out)
}

/// Every read of `db` agrees with `model` (at `snap` when given): `get`
/// (and `get_at`) of every key in `probe`, `multi_get`, a forward and a
/// reverse scan, and at every model key a `seek`, `next`, `prev` and a
/// `seek_for_prev`.
#[track_caller]
pub fn check_reads(db: &Db, model: &Model, snap: Option<&Snapshot>, probe: &[Vec<u8>], ctx: &str) {
    for k in probe {
        let got = match snap {
            None => db.get(k),
            Some(s) => db.get_at(s, k),
        }
        .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
        assert_eq!(got.as_ref(), model.get(k), "{ctx}: get {}", show(k));
    }
    if snap.is_none() {
        let keys: Vec<&[u8]> = probe.iter().map(Vec::as_slice).collect();
        let got = db
            .multi_get(&keys)
            .unwrap_or_else(|e| panic!("{ctx}: multi_get: {e}"));
        for (k, g) in probe.iter().zip(got) {
            assert_eq!(g.as_ref(), model.get(k), "{ctx}: multi_get {}", show(k));
        }
    }
    let io = || match snap {
        None => IterOptions::default(),
        Some(s) => IterOptions::default().snapshot(s),
    };
    let want: Vec<(Vec<u8>, Vec<u8>)> = model.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let mut it = db.iter(io()).unwrap_or_else(|e| panic!("{ctx}: iter: {e}"));
    it.seek_to_first()
        .unwrap_or_else(|e| panic!("{ctx}: seek_to_first: {e}"));
    let fwd = collect_fwd(&mut it).unwrap_or_else(|e| panic!("{ctx}: forward scan: {e}"));
    assert!(
        fwd == want,
        "{ctx}: forward scan ({} entries, want {})",
        fwd.len(),
        want.len()
    );
    it.seek_to_last()
        .unwrap_or_else(|e| panic!("{ctx}: seek_to_last: {e}"));
    let mut rev = collect_rev(&mut it).unwrap_or_else(|e| panic!("{ctx}: reverse scan: {e}"));
    rev.reverse();
    assert!(
        rev == want,
        "{ctx}: reverse scan ({} entries, want {})",
        rev.len(),
        want.len()
    );
    for (i, (k, v)) in want.iter().enumerate() {
        it.seek(k)
            .unwrap_or_else(|e| panic!("{ctx}: seek {}: {e}", show(k)));
        assert_eq!(
            (it.key(), it.value()),
            (Some(k.as_slice()), Some(v.as_slice())),
            "{ctx}: seek {}",
            show(k)
        );
        it.next()
            .unwrap_or_else(|e| panic!("{ctx}: next after {}: {e}", show(k)));
        let nk = want.get(i + 1).map(|(k, _)| k.as_slice());
        assert_eq!(it.key(), nk, "{ctx}: next after {}", show(k));
        if nk.is_some() {
            it.prev()
                .unwrap_or_else(|e| panic!("{ctx}: prev to {}: {e}", show(k)));
            assert_eq!(
                (it.key(), it.value()),
                (Some(k.as_slice()), Some(v.as_slice())),
                "{ctx}: next then prev at {}",
                show(k)
            );
        }
        it.seek_for_prev(k)
            .unwrap_or_else(|e| panic!("{ctx}: seek_for_prev {}: {e}", show(k)));
        assert_eq!(
            it.value(),
            Some(v.as_slice()),
            "{ctx}: seek_for_prev {}",
            show(k)
        );
    }
}

/// The boundary fixture read back (`ilv_read_model::boundary_fixture_reads`, and
/// the canary's).
pub fn boundary_reads() {
    let (fs, model) = boundary_store();
    let db = open(&fs, opts(ilv(4))).expect("open");
    let probe: Vec<Vec<u8>> = model.keys().cloned().chain([b"g9999".to_vec()]).collect();
    check_reads(&db, &model, None, &probe, "boundary fixture");
    // A compaction reads the ILV table as its input and writes an ILV one.
    db.compact_all().expect("compact_all");
    check_reads(
        &db,
        &model,
        None,
        &probe,
        "boundary fixture after compact_all",
    );
    db.close().unwrap();
    let ts = verify_util::sim_tables(&fs);
    assert!(
        ts.iter().all(is_ilv),
        "every table after compact_all is ILV"
    );
}

// ───────────────────────────── corruption ─────────────────────────────

/// `fs`'s only table with byte `at` of page `p` changed by `f`.
pub fn edit_table(fs: &SimFs, f: impl FnOnce(&mut Vec<PageBuf>, u64)) {
    let ts = verify_util::sim_tables(fs);
    let t = &ts[0];
    let mut pages = pages_of(t);
    f(&mut pages, t.identity().seed());
    verify_util::rewrite(fs, &t.path, pages.as_flattened());
}

pub fn reseal(b: &mut PageBuf, seed: u64) {
    let sum = crate::ilv_page_util::xxh3(&b[..0xFF8], seed);
    b[0xFF8..].copy_from_slice(&sum.to_le_bytes());
}

/// The keys whose value touches page `p` of the boundary table: the
/// entries of key page `p`, or the stream values with a byte in value
/// page `p`.
pub fn touching(fs: &SimFs, p: u32) -> BTreeSet<Vec<u8>> {
    let ts = verify_util::sim_tables(fs);
    let r = read_table(&ts[0], Some(4));
    r.entries
        .iter()
        .filter(|e| e.page == p || e.value_pages.contains(&p))
        .map(|e| e.key.clone())
        .collect()
}

/// One flipped byte at `(page, offset)` of the boundary table: a full scan
/// fails with `Corruption`, every get of a key whose value does not touch
/// the page answers right, and every get of one that does is
/// `Corruption`.
pub fn flipped_byte(page: u32, offset: usize, what: &str) {
    let (base, model) = boundary_store();
    let hit = touching(&base, page);
    assert!(
        !hit.is_empty(),
        "{what}: fixture: page {page} touches no value"
    );
    let fs = base.fork();
    edit_table(&fs, |pages, _| pages[page as usize][offset] ^= 0x10);
    {
        let db = open(&fs, opts(ilv(4))).expect("open");
        let mut it = db.iter(IterOptions::default()).expect("iter");
        let r = it
            .seek_to_first()
            .and_then(|()| collect_fwd(&mut it).map(|_| ()));
        assert!(
            matches!(r, Err(Error::Corruption(_))),
            "{what}: a full scan over flipped page {page} must be Corruption, got {r:?}"
        );
    }
    let db = open(&fs, opts(ilv(4))).expect("open");
    for (k, v) in &model {
        if hit.contains(k) {
            continue;
        }
        let got = db.get(k).unwrap_or_else(|e| {
            panic!("{what}: get {} (does not touch page {page}): {e}", show(k))
        });
        assert_eq!(got.as_ref(), Some(v), "{what}: get {}", show(k));
    }
    for k in &hit {
        let r = db.get(k);
        assert!(
            matches!(r, Err(Error::Corruption(_))),
            "{what}: get {} (touches page {page}) must be Corruption, got {:?}",
            show(k),
            r.map(|v| v.map(|v| v.len()))
        );
    }
}

/// A flipped byte in an own value page that no other key page covers.
pub fn flipped_own_value_page() {
    flipped_byte(1, 100, "own value page 1");
}
