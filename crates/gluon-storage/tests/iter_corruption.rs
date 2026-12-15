//! Slice 048a, acceptance §6.4: **corruption** through `Db::iter`.
//!
//! A store holding one L0 table (the `getpath_util::PathStore`
//! construction) whose pages the test replaces under the open store
//! (`SwapFs`), before any read of them:
//!
//! - **key page flip**: one unresealed bit flip in a middle group's key
//!   page (an inline store);
//! - **run page flip**: one unresealed bit flip in a run page of a group
//!   with runs (`mixed_spec`: every fourth value 1,500 B);
//! - **`CONT_NEXT` cleared**: a key with 400 versions spanning key pages
//!   (written under a snapshot so the flush keeps them), a middle page of
//!   its chain with `CONT_NEXT` cleared and resealed, the next page keeping
//!   `CONT_PREV` (each page valid alone; only the link check catches it);
//! - **out of order across key pages**: two adjacent one-page groups
//!   swapped, each restamped with its own position and resealed (each page
//!   valid alone; the pair across the boundary is out of order).
//!
//! For each, with the block cache off and at 8 MiB:
//!
//! - a walk from `seek_to_first` returns only the model's pairs, in order,
//!   every live key before the damaged group, and then `Corruption` from
//!   the call that reaches it; never a wrong pair, never a panic;
//! - after the error the iterator is invalid, `next` is `Ok` and invalid,
//!   and a re-seek before the damage succeeds;
//! - a walk whose `upper_bound` stops before the damaged group gives no
//!   error (read-ahead must not surface damage the walk never reaches);
//! - for the key-page cases, a `seek` into the damaged group is
//!   `Corruption` itself.
//!
//! [`fixtures_are_detected_by_scan`] checks each construction against
//! `Db::scan` (green before the slice: it validates the fixtures).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test iter_corruption`.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;
mod getpath_util;

mod bg_util;
mod iter_util;

use std::collections::BTreeMap;
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::table2::PAGE_SIZE;
use gluon_storage::{Db, Error, IterOptions};

use g3d_util::Geometry;
use getcpu_util::reseal;
use getpath_util::{Page, PathStore, inline_spec, mixed_spec};
use iter_util::{Pairs, assert_pairs, show};

/// `CONT_PREV` and `CONT_NEXT` in a key page's flags (`0x02`, design 04
/// §1.3).
const CONT_PREV: u16 = 1 << 2;
const CONT_NEXT: u16 = 1 << 3;

fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// One damaged store: replaced pages, and the group the walk must not pass.
struct Damage {
    name: String,
    store: PathStore,
    pages: Vec<(u32, Page)>,
    /// The first damaged group.
    group: u32,
    /// Whether a seek into the damaged group must itself fail.
    seek_fails: bool,
}

impl Damage {
    fn open(&self, cache: u64) -> Db {
        let ctx = format!("{}, cache {cache}", self.name);
        let (db, swap) = self.store.open(g4_util::read_opts(cache), &ctx);
        for (p, bytes) in &self.pages {
            swap.set_page(&self.store.path, *p, bytes);
        }
        db
    }

    fn want(&self) -> Pairs {
        self.store
            .model
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    /// The live keys strictly before the damaged group's first entry: the
    /// group before it ends at `last[group - 1]`; keys below that key are
    /// in groups the walk reads before the damage.
    fn safe_end(&self) -> Vec<u8> {
        assert!(self.group > 0, "{}: test bug: damage in group 0", self.name);
        self.store.geo.last[self.group as usize - 1].0.clone()
    }
}

/// A store whose key `hot` has 400 versions spanning key pages between
/// 200 short keys on each side, inline values, written under a snapshot
/// (so the flush keeps every version) into one L0 table.
fn versions_store() -> PathStore {
    let name = "iter versions";
    let sim = SimFs::new();
    let mut o = g4_util::build_opts();
    o.inline_value_max = 2048;
    o.old_version_inline_max = 2048;
    let db = Db::open(Arc::new(sim.clone()), g3c_util::dir(), o).unwrap();
    let snap = db.snapshot();
    let mut model = BTreeMap::new();
    let mut put = |k: Vec<u8>, v: Vec<u8>| {
        db.put(&k, &v).unwrap();
        model.insert(k, v);
    };
    for k in 0..200u64 {
        put(
            format!("a/{k:05}").into_bytes(),
            getpath_util::value(b"a", k, 20),
        );
    }
    for s in 0..400u64 {
        put(b"hot".to_vec(), getpath_util::value(b"hot", s, 30));
    }
    for k in 0..200u64 {
        put(
            format!("z/{k:05}").into_bytes(),
            getpath_util::value(b"z", k, 20),
        );
    }
    db.flush().unwrap();
    drop(snap);
    assert_eq!(
        db.shape().tables.iter().sum::<usize>(),
        1,
        "{name}: one table"
    );
    db.close().unwrap();
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    let live = g3c_util::assert_store_v2(&fs, name).pop().unwrap();
    let geo = Geometry::of(&live.table);
    let path = g3c_util::table_path(live.meta.number);
    let bytes = fs.read_all(&path).unwrap();
    let seed = g3c_util::identity(&live.meta).seed();
    let keys = model.keys().cloned().collect();
    PathStore {
        name: name.to_owned(),
        sim,
        model,
        keys,
        live,
        geo,
        path,
        bytes,
        seed,
    }
}

fn key_page_flip() -> Damage {
    let store = PathStore::build("iter inline", &inline_spec(600), 0x048A_0001);
    let o = store.geo.groups() / 2;
    let p = store.key_page(o);
    let mut bad = store.page(p);
    bad[0x300] ^= 0x10;
    Damage {
        name: format!("key page {p} (group {o}) flipped"),
        store,
        pages: vec![(p, bad)],
        group: o,
        seek_fails: true,
    }
}

fn run_page_flip() -> Damage {
    let store = PathStore::build("iter mixed", &mixed_spec(600), 0x048A_0002);
    let g = store.geo.groups();
    let o = (g / 2..g)
        .find(|&o| store.geo.len[o as usize] > 1 && !store.live_keys_of(o).is_empty())
        .expect("test bug: no group with run pages");
    let p = store.key_page(o) + 1;
    let mut bad = store.page(p);
    bad[0x40] ^= 0x01;
    Damage {
        name: format!("run page {p} (group {o}) flipped"),
        store,
        pages: vec![(p, bad)],
        group: o,
        seek_fails: false,
    }
}

fn cont_next_cleared() -> Damage {
    let store = versions_store();
    let g = store.geo.groups();
    // A key page in the middle of the chain: CONT_PREV and CONT_NEXT set.
    let o = (1..g - 1)
        .find(|&o| {
            let f = le16(&store.page(store.key_page(o)), 0x02);
            f & CONT_PREV != 0 && f & CONT_NEXT != 0
        })
        .expect("test bug: no middle key page of a version chain");
    let p = store.key_page(o);
    let mut bad = store.page(p);
    let f = le16(&bad, 0x02) & !CONT_NEXT;
    put16(&mut bad, 0x02, f);
    reseal(&mut bad, store.seed);
    Damage {
        name: format!("CONT_NEXT cleared on key page {p} (group {o})"),
        store,
        pages: vec![(p, bad)],
        group: o,
        seek_fails: false,
    }
}

fn groups_swapped() -> Damage {
    let store = PathStore::build("iter inline swap", &inline_spec(600), 0x048A_0003);
    let g = store.geo.groups();
    let o = (g / 2..g - 2)
        .find(|&o| {
            let (a, b) = (o as usize, o as usize + 1);
            store.geo.len[a] == 1
                && store.geo.len[b] == 1
                && store.geo.page[b] == store.geo.page[a] + 1
                && !store.live_keys_of(o).is_empty()
                && !store.live_keys_of(o + 1).is_empty()
        })
        .expect("test bug: no two adjacent one-page groups");
    let (a, b) = (store.key_page(o), store.key_page(o + 1));
    let (mut pa, mut pb) = (store.page(b), store.page(a));
    put32(&mut pa, 0xFF0, a);
    reseal(&mut pa, store.seed);
    put32(&mut pb, 0xFF0, b);
    reseal(&mut pb, store.seed);
    Damage {
        name: format!("key pages {a} and {b} (groups {o}, {}) swapped", o + 1),
        store,
        pages: vec![(a, pa), (b, pb)],
        group: o,
        seek_fails: true,
    }
}

fn damages() -> Vec<Damage> {
    vec![
        key_page_flip(),
        run_page_flip(),
        cont_next_cleared(),
        groups_swapped(),
    ]
}

fn is_corruption(r: &gluon_storage::Result<()>) -> bool {
    matches!(r, Err(Error::Corruption(_)))
}

fn check(d: &Damage, cache: u64) {
    let ctx = format!("{}, cache {cache}", d.name);
    let want = d.want();
    let safe_end = d.safe_end();
    let before: Vec<&(Vec<u8>, Vec<u8>)> = want.iter().filter(|(k, _)| *k < safe_end).collect();
    assert!(
        !before.is_empty(),
        "{ctx}: test bug: no key before the damage"
    );
    let db = d.open(cache);

    // A walk: only the model's pairs, every key before the damage, then
    // Corruption.
    let mut it = db.iter(IterOptions::default()).unwrap();
    let mut got = Pairs::new();
    let mut r = it.seek_to_first();
    while r.is_ok() && it.valid() {
        got.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
        assert!(got.len() <= want.len(), "{ctx}: more pairs than the model");
        r = it.next();
    }
    assert!(
        is_corruption(&r),
        "{ctx}: the walk ended with {r:?} after {} pairs, want Corruption",
        got.len()
    );
    assert_pairs(
        &got,
        &want[..got.len()].to_vec(),
        &format!("{ctx}: pairs before the error"),
    );
    assert!(
        got.len() >= before.len(),
        "{ctx}: Corruption after {} pairs, before the damaged group (whose first key \
         follows {})",
        got.len(),
        show(&safe_end)
    );
    assert!(!it.valid(), "{ctx}: valid after the error");
    assert_eq!(it.key(), None, "{ctx}");
    assert_eq!(it.value(), None, "{ctx}");
    it.next().expect("next on a failed iterator is Ok");
    assert!(!it.valid(), "{ctx}: next on a failed iterator");
    let (k0, v0) = before[0];
    it.seek(k0)
        .unwrap_or_else(|e| panic!("{ctx}: a re-seek before the damage: {e}"));
    assert_eq!(it.key(), Some(k0.as_slice()), "{ctx}: re-seek");
    assert_eq!(it.value(), Some(v0.as_slice()), "{ctx}: re-seek");
    drop(it);

    // A walk that stops before the damaged group: no error.
    let mut it = db
        .iter(IterOptions::default().upper_bound(&safe_end))
        .unwrap();
    let got = iter_util::walk_all(&mut it)
        .unwrap_or_else(|e| panic!("{ctx}: a walk bounded before the damage: {e}"));
    let w: Pairs = before.iter().map(|&p| p.clone()).collect();
    assert_pairs(
        &got,
        &w,
        &format!("{ctx}: a walk bounded before the damage"),
    );
    let mid = before[before.len() / 2].0.clone();
    let mut it = db
        .iter(
            IterOptions::default()
                .lower_bound(&mid)
                .upper_bound(&safe_end),
        )
        .unwrap();
    let got = iter_util::walk_all(&mut it)
        .unwrap_or_else(|e| panic!("{ctx}: a bounded walk from the middle: {e}"));
    assert_eq!(
        got.len(),
        before.iter().filter(|(k, _)| *k >= mid).count(),
        "{ctx}"
    );
    drop(it);

    // A seek into the damaged group.
    let k = d
        .store
        .live_keys_of(d.group)
        .into_iter()
        .next()
        .unwrap_or_else(|| safe_end.clone());
    let mut it = db.iter(IterOptions::default()).unwrap();
    let mut r = it.seek(&k);
    if d.seek_fails {
        assert!(
            is_corruption(&r),
            "{ctx}: seek {} into the damage: {r:?}",
            show(&k)
        );
    } else {
        let mut n = 0;
        while r.is_ok() && it.valid() {
            r = it.next();
            n += 1;
            assert!(n <= want.len(), "{ctx}: runaway walk");
        }
        assert!(
            is_corruption(&r),
            "{ctx}: a walk from {} ended {r:?}",
            show(&k)
        );
    }
    assert!(!it.valid(), "{ctx}: valid after the error");
    drop(it);
    db.close().unwrap();
}

#[test]
fn key_page_flip_is_corruption() {
    let d = key_page_flip();
    for cache in [0, 8 << 20] {
        check(&d, cache);
    }
}

#[test]
fn run_page_flip_is_corruption() {
    let d = run_page_flip();
    for cache in [0, 8 << 20] {
        check(&d, cache);
    }
}

#[test]
fn cont_link_mismatch_is_corruption() {
    let d = cont_next_cleared();
    for cache in [0, 8 << 20] {
        check(&d, cache);
    }
}

#[test]
fn out_of_order_across_key_pages_is_corruption() {
    let d = groups_swapped();
    for cache in [0, 8 << 20] {
        check(&d, cache);
    }
}

/// Fixture check (green before the slice): `Db::scan` reports each
/// construction as `Corruption`, so each is detectable on the scan path.
#[test]
fn fixtures_are_detected_by_scan() {
    for d in damages() {
        for cache in [0, 8 << 20] {
            let db = d.open(cache);
            let r = db.scan(b"", None, usize::MAX);
            assert!(
                matches!(r, Err(Error::Corruption(_))),
                "{}, cache {cache}: scan gave {:?}",
                d.name,
                r.map(|v| v.len())
            );
            db.close().unwrap();
        }
    }
    let _ = PAGE_SIZE;
}
