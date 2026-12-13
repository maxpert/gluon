//! Slice 043, acceptance 1: **typed lookups**. A lookup states the class
//! it expects (`Key` for a key page, whether of the `Data` or the `Key`
//! class of design 04 §2.3; `Run` for a run page); a cached page of the
//! other sort is `Corruption` (§1.8), never a panic and never bytes read
//! as the wrong kind.
//!
//! A forged-page test at the cache level: a `Table2Cache` that answers
//! honestly except for the forged lookups, over an engine-built table
//! (one L0 table, `C` = 512, values of 100 B, 700 B and 1,500 B, some
//! straddling two run pages, and tombstones). It extends slice 038's
//! ruling 5 (`g3a_review.rs`: a `Key` page for a `Run` lookup on
//! `get_value`, `get` + `read_value` and the cached iterator) with:
//!
//! - **a `Run` page for a `Key` lookup** (both classes of key page: groups
//!   with runs and groups of inline values only), on `get`, `get_value`,
//!   `read_value`, an iterator's `seek` and its first `next`;
//! - **a `Key` page for the second `Run` lookup of a value across two run
//!   pages** (the first honest), on `get_value`;
//! - **the cached iterator's partial hit:** a warm cache whose key page
//!   hits and whose last run page of one group is answered with a `Key`
//!   page.
//!
//! The pages forged are real pages of the same table, verified by it when
//! an honest cache was filled (so only the class is wrong).
//!
//! **Guards on `main`:** `Table2` checks the class of every hit (slice 038
//! ruling 5, `run_hit`, and the key page's layout). They pin it while the
//! insert and lookup paths change. The engine's own cache (`cache::Pages`)
//! keys every page by `page << 1 | class`, so it can return a page of the
//! wrong class only if a wrong-class page was inserted; no public hook
//! inserts into a store's cache, so that is not tested at the engine level
//! (the smallest hook: a `#[doc(hidden)]` `Db` method that inserts a given
//! page under a given `(table, page, class)` key).

mod g3c_util;
mod g3d_util;
mod g4_util;

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use gluon_storage::Error;
use gluon_storage::key::MAX_SEQ;
use gluon_storage::table2::{CachedPage, PageClass, Table2Cache};

use g3c_util::{panic_text, show};
use g4_util::*;

fn store() -> Store {
    fn deleted(i: usize) -> bool {
        i % 17 == 9
    }
    Store::build(
        "typed",
        &[
            Region::new("i", 400, all_inline),
            Region {
                deleted,
                ..Region::new("m", 900, mixed)
            },
            Region::new("r", 400, all_run),
        ],
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Forge {
    Honest,
    /// Every `Key` lookup is answered with a run page.
    RunForKey,
    /// `Run` lookups of these pages are answered with a key page.
    KeyForRun,
}

/// An honest page cache, except for the lookups `forge` names.
struct Forger {
    pages: HashMap<(u64, u32, bool), Arc<CachedPage>>,
    forge: Forge,
    /// `KeyForRun`: the run pages whose lookups are forged.
    forged_runs: Vec<u32>,
    a_run_page: Arc<CachedPage>,
    a_key_page: Arc<CachedPage>,
    served: u64,
}

fn is_key(c: PageClass) -> bool {
    c == PageClass::Key
}

impl Table2Cache for Forger {
    fn get(&mut self, object_id: u64, page: u32, class: PageClass) -> Option<Arc<CachedPage>> {
        match (self.forge, class) {
            (Forge::RunForKey, PageClass::Key) => {
                self.served += 1;
                return Some(Arc::clone(&self.a_run_page));
            }
            (Forge::KeyForRun, PageClass::Run) if self.forged_runs.contains(&page) => {
                self.served += 1;
                return Some(Arc::clone(&self.a_key_page));
            }
            _ => {}
        }
        self.pages.get(&(object_id, page, is_key(class))).cloned()
    }

    fn insert(&mut self, object_id: u64, page: u32, class: PageClass, value: Arc<CachedPage>) {
        self.pages.insert((object_id, page, is_key(class)), value);
    }
}

/// A run page and a key page of the table, verified by it (an honest
/// cached scan).
fn real_pages(s: &Store) -> (Arc<CachedPage>, Arc<CachedPage>) {
    struct Rec(Vec<Arc<CachedPage>>);
    impl Table2Cache for Rec {
        fn get(&mut self, _: u64, _: u32, _: PageClass) -> Option<Arc<CachedPage>> {
            None
        }
        fn insert(&mut self, _: u64, _: u32, _: PageClass, value: Arc<CachedPage>) {
            self.0.push(value);
        }
    }
    let mut rec = Rec(Vec::new());
    let mut it = s.live.table.iter_cached(&mut rec);
    while it.next().expect("test bug: an honest scan").is_some() {}
    drop(it);
    let run = rec
        .0
        .iter()
        .find(|p| p.class() == PageClass::Run)
        .cloned()
        .expect("test bug: no run page");
    let key = rec
        .0
        .iter()
        .find(|p| p.class() == PageClass::Key)
        .cloned()
        .expect("test bug: no key page");
    (run, key)
}

type Real = (Arc<CachedPage>, Arc<CachedPage>);

fn forger(real: &Real, forge: Forge) -> Forger {
    Forger {
        pages: HashMap::new(),
        forge,
        forged_runs: Vec::new(),
        a_run_page: Arc::clone(&real.0),
        a_key_page: Arc::clone(&real.1),
        served: 0,
    }
}

fn no_panic<T>(ctx: &str, f: impl FnOnce() -> T) -> T {
    catch_unwind(AssertUnwindSafe(f))
        .unwrap_or_else(|p| panic!("{ctx}: panicked: {}", panic_text(&*p)))
}

fn assert_corruption<T: std::fmt::Debug>(r: Result<T, Error>, ctx: &str) {
    match r {
        Err(Error::Corruption(_)) => {}
        other => panic!("{ctx}: want Corruption, got {other:?}"),
    }
}

/// A `Run` page for a `Key` lookup, on every point path and on the
/// iterator, for every key (key pages with and without runs).
#[test]
fn a_run_page_returned_for_a_key_lookup_is_corruption() {
    let s = store();
    let t = &s.live.table;
    let real = real_pages(&s);
    let mut honest = forger(&real, Forge::Honest);
    let mut runless = 0;
    for key in &s.keys {
        let ctx = format!("run page for a Key lookup: {}", show(key));
        runless += u32::from(s.run_pages(s.group(key)) == 0);
        let mut c = forger(&real, Forge::RunForKey);
        let r = no_panic(&ctx, || t.get(key, MAX_SEQ, &mut c));
        assert_corruption(r, &format!("{ctx}: get"));
        let mut out = Vec::new();
        let r = no_panic(&ctx, || t.get_value(key, MAX_SEQ, &mut c, &mut out));
        assert_corruption(r, &format!("{ctx}: get_value"));
        let found = t
            .get(key, MAX_SEQ, &mut honest)
            .unwrap_or_else(|e| panic!("{ctx}: honest get: {e}"))
            .unwrap_or_else(|| panic!("{ctx}: honest get found nothing"));
        let r = no_panic(&ctx, || t.read_value(&found, &mut c, &mut out));
        assert_corruption(r, &format!("{ctx}: read_value"));
        let r = no_panic(&ctx, || {
            let mut it = t.iter_cached(&mut c);
            it.seek(key)
        });
        assert_corruption(r, &format!("{ctx}: seek"));
        assert!(c.served > 0, "{ctx}: test bug: nothing forged");
    }
    assert!(runless > 0, "test bug: no key page without a run");
    let mut c = forger(&real, Forge::RunForKey);
    let r = no_panic("iterator", || {
        let mut it = t.iter_cached(&mut c);
        it.next().map(|e| e.map(|e| e.key.to_vec()))
    });
    assert_corruption(r, "run page for a Key lookup: the iterator's first next");
}

/// A `Key` page for the second `Run` lookup of a value across two run
/// pages (the first honest): `Corruption`, not a value spliced from a key
/// page's bytes.
#[test]
fn a_key_page_returned_for_the_second_run_page_of_a_value_is_corruption() {
    let s = store();
    let t = &s.live.table;
    let real = real_pages(&s);
    let mut straddling = 0;
    for key in &s.keys {
        let needed = s.needed(key);
        if needed.len() < 2 {
            continue;
        }
        straddling += 1;
        let ctx = format!("key page for run page {} of {}", needed[1], show(key));
        let mut c = forger(&real, Forge::KeyForRun);
        c.forged_runs = vec![needed[1]];
        let mut out = Vec::new();
        let r = no_panic(&ctx, || t.get_value(key, MAX_SEQ, &mut c, &mut out));
        assert_corruption(r, &format!("{ctx}: get_value"));
        assert_eq!(c.served, 1, "{ctx}: test bug: forged {} lookups", c.served);
    }
    assert!(straddling >= 20, "test bug: {straddling} straddling values");
}

/// The cached iterator's partial hit: with a warm cache, the key page of a
/// group hits, and the lookup of its last run page is answered with a key
/// page: the scan ends in `Corruption` and yields only entries before that
/// group.
#[test]
fn a_key_page_returned_for_a_run_lookup_after_a_key_page_hit_is_corruption() {
    let s = store();
    let t = &s.live.table;
    let real = real_pages(&s);
    let groups: Vec<u32> = (0..s.geo.groups())
        .filter(|&o| s.run_pages(o) > 1)
        .collect();
    assert!(
        groups.len() >= 3,
        "test bug: {} groups with 2+ run pages",
        groups.len()
    );
    for &o in groups.iter().step_by(3) {
        let last_run = s.key_page(o) + s.run_pages(o) as u32;
        let ctx = format!("key page for run page {last_run} (group {o})");
        let mut c = forger(&real, Forge::Honest);
        {
            let mut it = t.iter_cached(&mut c);
            while it.next().expect("test bug: warm scan").is_some() {}
        }
        c.forge = Forge::KeyForRun;
        c.forged_runs = vec![last_run];
        let first_of_group = s.keys_of(o)[0].clone();
        let (got, err) = no_panic(&ctx, || {
            let mut it = t.iter_cached(&mut c);
            let mut got = Vec::new();
            loop {
                match it.next() {
                    Ok(Some(e)) => got.push(e.key.to_vec()),
                    Ok(None) => return (got, None),
                    Err(e) => return (got, Some(e)),
                }
            }
        });
        assert!(
            matches!(err, Some(Error::Corruption(_))),
            "{ctx}: the scan ended with {err:?} after {} entries",
            got.len()
        );
        assert!(
            got.iter().all(|k| *k < first_of_group),
            "{ctx}: the scan yielded an entry of the forged group or after it"
        );
        assert!(c.served > 0, "{ctx}: test bug: nothing forged");
    }
}
