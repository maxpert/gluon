//! Versions that span key pages (acceptance §4.3, D03 §6.8): fixtures and
//! named scenarios, shared by `rev_pages.rs` and `rev_canary.rs`.
//!
//! Included as `#[path = "rev_util/pages.rs"] mod rev_pages_util;` by
//! files that also declare `mod bg_util; mod iter_util; mod rev_util;
//! mod g3c_util; mod g3d_util;` (the store's tables, opened read-only from
//! the manifest, and their group geometry).
//!
//! A **chain** is one user key whose versions fill more than one key page
//! (`CONT_NEXT` on each page but the last, `CONT_PREV` on each but the
//! first). Versions are written oldest first with a snapshot taken after
//! each, so the flush keeps every one and each can be read as the newest
//! visible version. Forward order is seq descending, so the chain's first
//! page holds the newest versions and its last page the oldest: a reverse
//! walk meets the oldest first and must not decide the key until it has
//! passed the chain's first page (and every other source).
//!
//! The reads checked at a snapshot ([`check_at`]): a reverse walk from
//! `seek_to_last` to the start; `seek_for_prev` on the key, on the key
//! after it and on a key just below it, each followed by `prev` steps and
//! a switch back with `next`; `seek` on the key then `prev`.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::Seq;
use gluon_storage::{Db, IterOptions, Options, Snapshot};

use crate::g3c_util;
use crate::g3d_util::Geometry;
use crate::iter_util::{VModel, assert_pairs, open_on, show};
use crate::rev_util::named::opts;
use crate::rev_util::{ModelCursor, Step, bounded, reversed, walk_rev_all};

/// How the chain's versions are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Values {
    /// 30-byte values inline in the key pages (`C` = `O` = 2,048).
    Inline,
    /// 30-byte values in run pages (`C` = `O` = 0).
    Runs,
}

pub fn chain_opts(cache: u64, values: Values) -> Options {
    let mut o = opts(cache);
    match values {
        Values::Inline => {
            o.inline_value_max = 2048;
            o.old_version_inline_max = 2048;
        }
        Values::Runs => {
            o.inline_value_max = 0;
            o.old_version_inline_max = 0;
        }
    }
    o
}

/// A store under test: the model, and a snapshot after every write that
/// matters, with its seq.
pub struct Store {
    pub sim: SimFs,
    pub db: Db,
    pub vm: VModel,
    pub snaps: Vec<(String, Snapshot)>,
    pub last: Seq,
}

impl Store {
    pub fn new(o: &Options, ctx: &str) -> Store {
        let sim = SimFs::new();
        let db = open_on(Arc::new(sim.clone()), o, ctx);
        Store {
            sim,
            db,
            vm: VModel::default(),
            snaps: Vec::new(),
            last: 0,
        }
    }

    pub fn put(&mut self, k: &[u8], v: &[u8]) -> Seq {
        self.last = self.db.put(k, v).unwrap();
        self.vm.put(k, v, self.last);
        self.last
    }

    pub fn del(&mut self, k: &[u8]) -> Seq {
        self.last = self.db.delete(k).unwrap();
        self.vm.del(k, self.last);
        self.last
    }

    pub fn snap(&mut self, name: String) {
        self.snaps.push((name, self.db.snapshot()));
    }

    /// `n` neighbour keys `{prefix}{i:05}`.
    pub fn neighbours(&mut self, prefix: &str, n: u32) {
        for i in 0..n {
            let k = format!("{prefix}{i:05}").into_bytes();
            self.put(&k, &value(&k, 0, 20));
        }
    }

    /// `versions` versions of `key`, oldest first, a snapshot after each
    /// (named by the version's index); every `tomb_every`-th version (if
    /// any) a tombstone. Returns the seqs, oldest first.
    pub fn chain(&mut self, key: &[u8], versions: u32, tomb_every: Option<u32>) -> Vec<Seq> {
        let mut seqs = Vec::new();
        for v in 1..=versions {
            let s = match tomb_every {
                Some(t) if v % t == 0 => self.del(key),
                _ => self.put(key, &value(key, u64::from(v), 30)),
            };
            seqs.push(s);
            self.snap(format!("{} version {v}", show(key)));
        }
        seqs
    }

    /// The live tables, from the manifest, with their geometry.
    pub fn tables(&self, ctx: &str) -> Vec<(g3c_util::LiveTable, Geometry)> {
        let fs: Arc<dyn Fs> = Arc::new(self.sim.clone());
        g3c_util::assert_store_v2(&fs, ctx)
            .into_iter()
            .map(|t| {
                let g = Geometry::of(&t.table);
                (t, g)
            })
            .collect()
    }

    /// Every (seq -> group) of `key`'s versions in the table that holds
    /// them, by table number.
    pub fn groups_of(&self, key: &[u8], ctx: &str) -> BTreeMap<u64, BTreeMap<Seq, u32>> {
        let mut out = BTreeMap::new();
        for (t, geo) in self.tables(ctx) {
            let mut it = t.table.iter();
            let mut m = BTreeMap::new();
            while let Some(e) = it
                .next()
                .unwrap_or_else(|e| panic!("{ctx}: table scan: {e}"))
            {
                if e.key == key {
                    m.insert(e.seq, geo.group_of(e.key, e.seq));
                }
            }
            if !m.is_empty() {
                out.insert(t.meta.number, m);
            }
        }
        out
    }

    /// Every snapshot, and the latest seq (no snapshot).
    pub fn reads(&self) -> Vec<(String, Seq, Option<&Snapshot>)> {
        let mut r: Vec<(String, Seq, Option<&Snapshot>)> = self
            .snaps
            .iter()
            .map(|(n, s)| (n.clone(), s.seq(), Some(s)))
            .collect();
        r.push(("latest".into(), self.last, None));
        r
    }
}

/// A value naming its key and tag, `len` bytes.
pub fn value(key: &[u8], tag: u64, len: usize) -> Vec<u8> {
    let mut v = format!("{}#{tag}:", key.escape_ascii()).into_bytes();
    v.resize(len.max(v.len()), b'.');
    v
}

/// `k` with its last byte less one (a key just below `k`), or `k` less
/// its last byte when that byte is 0.
pub fn just_below(k: &[u8]) -> Vec<u8> {
    let mut b = k.to_vec();
    match b.last_mut() {
        Some(0) => {
            b.pop();
        }
        Some(x) => *x -= 1,
        None => {}
    }
    b
}

/// The reads of the module docs at one seq, against the model.
pub fn check_at(
    db: &Db,
    vm: &VModel,
    read: &(String, Seq, Option<&Snapshot>),
    keys: &[&[u8]],
    ctx: &str,
) {
    let (name, seq, snap) = read;
    let ctx = format!("{ctx}, {name} (seq {seq})");
    let want = bounded(vm, *seq, None, None);
    let mut io = IterOptions::default();
    if let Some(s) = snap {
        io = io.snapshot(s);
    }
    let mut it = db
        .iter(io)
        .unwrap_or_else(|e| panic!("{ctx}: Db::iter: {e}"));
    let got = walk_rev_all(&mut it).unwrap_or_else(|e| panic!("{ctx}: reverse walk: {e}"));
    assert_pairs(&got, &reversed(&want), &format!("{ctx}: reverse walk"));
    for k in keys {
        let after = {
            let mut a = k.to_vec();
            a.push(0);
            // The first live key above `k`, if any; else past everything.
            want.iter()
                .map(|p| p.0.clone())
                .find(|p| p.as_slice() > *k)
                .unwrap_or(a)
        };
        let plans: Vec<Vec<Step>> = vec![
            vec![
                Step::SeekForPrev(k.to_vec()),
                Step::Prev,
                Step::Next,
                Step::Next,
            ],
            vec![
                Step::SeekForPrev(after.clone()),
                Step::Prev,
                Step::Prev,
                Step::Next,
            ],
            vec![Step::SeekForPrev(just_below(k)), Step::Next, Step::Prev],
            vec![Step::Seek(k.to_vec()), Step::Prev, Step::Next, Step::Prev],
        ];
        for (i, plan) in plans.iter().enumerate() {
            let mut m = ModelCursor::new(want.clone(), None);
            for (j, s) in plan.iter().enumerate() {
                s.apply(
                    &mut it,
                    &mut m,
                    &format!("{ctx}, key {}, plan {i}, step {j}", show(k)),
                );
            }
        }
    }
}

/// The groups `seqs` lie in (one table), as a sorted set; asserts they
/// are all in one table.
fn span(s: &Store, key: &[u8], ctx: &str) -> (BTreeMap<Seq, u32>, BTreeSet<u32>) {
    let by_table = s.groups_of(key, ctx);
    assert_eq!(
        by_table.len(),
        1,
        "{ctx}: test bug: {} in {} tables",
        show(key),
        by_table.len()
    );
    let m = by_table.into_values().next().unwrap();
    let g: BTreeSet<u32> = m.values().copied().collect();
    (m, g)
}

/// The reads that matter for a chain: for each group of the chain, the
/// snapshots after its newest, middle and oldest version (the versions at
/// the chain's page boundaries included); the snapshot `below` (an index
/// into [`Store::reads`]: below every version); the latest.
fn chain_reads<'s>(
    s: &'s Store,
    seqs: &[Seq],
    groups: &BTreeMap<Seq, u32>,
    below: Option<usize>,
) -> Vec<(String, Seq, Option<&'s Snapshot>)> {
    let all = s.reads();
    let mut pick = BTreeSet::new();
    let mut per_group: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (i, sq) in seqs.iter().enumerate() {
        if let Some(g) = groups.get(sq) {
            per_group.entry(*g).or_default().push(i);
        }
    }
    for v in per_group.values() {
        pick.insert(v[0]);
        pick.insert(v[v.len() / 2]);
        pick.insert(v[v.len() - 1]);
    }
    let mut out: Vec<(String, Seq, Option<&Snapshot>)> = Vec::new();
    for (name, seq, snap) in &all {
        if seqs
            .iter()
            .position(|x| x == seq)
            .is_some_and(|i| pick.contains(&i))
        {
            out.push((name.clone(), *seq, *snap));
        }
    }
    if let Some(b) = below {
        let (n, sq, sn) = &all[b];
        out.push((format!("{n} (below every version)"), *sq, *sn));
    }
    out.push(all.last().cloned().unwrap());
    out
}

/// Builds a one-table store: `before` neighbours, a chain of `versions`
/// of `hot`, `after` neighbours; flushed. Returns it, the chain's seqs and
/// its groups.
pub fn one_table_chain(
    cache: u64,
    values: Values,
    versions: u32,
    tomb_every: Option<u32>,
    ctx: &str,
) -> (Store, Vec<Seq>, BTreeMap<Seq, u32>, BTreeSet<u32>) {
    let mut s = Store::new(&chain_opts(cache, values), ctx);
    s.neighbours("a/", 100);
    s.snap("before the chain".into());
    let seqs = s.chain(HOT, versions, tomb_every);
    s.neighbours("z/", 100);
    s.db.flush().unwrap();
    let (m, g) = span(&s, HOT, ctx);
    (s, seqs, m, g)
}

pub const HOT: &[u8] = b"m/hot";

/// The fewest versions (searched in steps of 16) whose chain spans exactly
/// `groups` key pages in a one-table store.
pub fn versions_for(values: Values, groups: usize, ctx: &str) -> u32 {
    let mut v = 16;
    loop {
        let (s, _, _, g) = one_table_chain(0, values, v, None, ctx);
        let n = g.len();
        s.db.close().unwrap();
        if n == groups {
            return v;
        }
        assert!(
            n < groups,
            "{ctx}: test bug: {v} versions span {n} key pages, past {groups}"
        );
        v += 16;
        assert!(
            v < 20_000,
            "{ctx}: test bug: no version count spans {groups} pages"
        );
    }
}

/// One key whose versions cross one, two and three key-page boundaries,
/// at every interesting snapshot (above all versions, inside the run on
/// each page, below all), values inline and in run pages, the cache off
/// and on. (Canary `RevIgnoresContPrev`: the pending canary.)
pub fn versions_cross_key_pages() {
    // Every fixture first, so that each is checked before any read.
    let mut cases = Vec::new();
    for values in [Values::Inline, Values::Runs] {
        for crossings in 1..=3usize {
            let ctx = format!("{values:?}, {crossings} page crossings");
            let v = versions_for(values, crossings + 1, &ctx);
            eprintln!("{ctx}: {v} versions");
            cases.push((values, crossings, v, ctx));
        }
    }
    for (values, crossings, v, ctx) in cases {
        for cache in crate::rev_util::named::CACHES {
            let ctx = format!("{ctx}, {v} versions, cache {cache}");
            let (s, seqs, groups, g) = one_table_chain(cache, values, v, None, &ctx);
            assert_eq!(g.len(), crossings + 1, "{ctx}: test bug: span {g:?}");
            let reads = chain_reads(&s, &seqs, &groups, Some(0));
            for r in &reads {
                check_at(&s.db, &s.vm, r, &[HOT], &ctx);
            }
            drop(reads);
            let Store { db, snaps, .. } = s;
            drop(snaps);
            db.close().unwrap();
        }
    }
}

/// The chain's newest visible version a tombstone on an earlier page and
/// a value first on the page after it: every third version is a
/// tombstone, and every tombstone on a page that is not the chain's last
/// is read as the newest visible version. At least one such read has a
/// value as the next page's first entry (asserted).
pub fn tombstone_on_the_earlier_page() {
    for cache in crate::rev_util::named::CACHES {
        let ctx = format!("tombstone on the earlier page, cache {cache}");
        let (s, seqs, all, g) = one_table_chain(cache, Values::Inline, 400, Some(3), &ctx);
        assert!(g.len() >= 3, "{ctx}: test bug: span {g:?}");
        let last_group = *g.iter().last().unwrap();
        // Tombstones are entries too: `all` maps every version's group.
        let first_of = |grp: u32| -> Option<Seq> {
            // The first entry of a group in forward order: its newest.
            all.iter()
                .filter(|(_, gg)| **gg == grp)
                .map(|(sq, _)| *sq)
                .max()
        };
        let mut useful = 0;
        let mut reads = Vec::new();
        for (i, sq) in seqs.iter().enumerate() {
            let tomb = (i as u32 + 1).is_multiple_of(3);
            let Some(&grp) = all.get(sq) else { continue };
            if !tomb || grp == last_group {
                continue;
            }
            if let Some(f) = first_of(grp + 1)
                && seqs
                    .iter()
                    .position(|x| *x == f)
                    .is_some_and(|j| !(j as u32 + 1).is_multiple_of(3))
            {
                useful += 1;
            }
            let (n, s2) = &s.snaps[1 + i];
            assert_eq!(s2.seq(), *sq, "test bug: snapshot order");
            reads.push((n.clone(), *sq, Some(s2)));
        }
        assert!(
            useful > 0,
            "{ctx}: test bug: no tombstone on a page whose next page starts with a value"
        );
        reads.push(("latest".into(), s.last, None));
        for r in &reads {
            check_at(&s.db, &s.vm, r, &[HOT], &ctx);
        }
        drop(reads);
        let Store { db, snaps, .. } = s;
        drop(snaps);
        db.close().unwrap();
    }
}
