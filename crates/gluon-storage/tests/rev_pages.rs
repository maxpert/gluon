//! Slice 048b, acceptance §4.3: **versions spanning key pages** (fixed
//! cases, D03 §6.8; `the design notes`).
//!
//! One key with enough versions to cross one, two and three key pages
//! (`CONT_PREV`/`CONT_NEXT` chains), read in reverse at a snapshot above
//! all its versions, inside the run on each page (the versions at each
//! page boundary included), and below all of them; then:
//!
//! - the newest visible version a tombstone on the earlier page and a
//!   value first on the later one;
//! - the same key also in the memtable and in L0 (and a deeper level),
//!   each holding a chain;
//! - the key at a table's first entry and at its last;
//! - keys at a level's table boundaries (a level of several tables, every
//!   key a chain).
//!
//! `prev` (and `seek_for_prev`) give exactly the model's value or skip the
//! key; the fixtures and the reads are `rev_util/pages.rs`'s.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rev_pages`.

mod bg_util;
mod g3c_util;
mod g3d_util;
mod iter_util;
#[path = "rev_util/pages.rs"]
mod rev_pages_util;
mod rev_util;

use gluon_storage::key::Seq;

use iter_util::show;
use rev_pages_util::*;

#[test]
fn versions_cross_one_two_and_three_key_pages() {
    versions_cross_key_pages();
}

#[test]
fn newest_a_tombstone_on_the_earlier_page() {
    tombstone_on_the_earlier_page();
}

/// The newest, middle and oldest version of each group `seqs` occupy, as
/// indexes into `seqs`.
fn picks(seqs: &[Seq], groups: &std::collections::BTreeMap<Seq, u32>) -> Vec<usize> {
    let mut per: std::collections::BTreeMap<u32, Vec<usize>> = Default::default();
    for (i, s) in seqs.iter().enumerate() {
        if let Some(g) = groups.get(s) {
            per.entry(*g).or_default().push(i);
        }
    }
    let mut out: Vec<usize> = per
        .values()
        .flat_map(|v| [v[0], v[v.len() / 2], v[v.len() - 1]])
        .collect();
    out.sort();
    out.dedup();
    out
}

/// The snapshot taken right after the write of `seq`.
fn snap_of(s: &Store, seq: Seq) -> (String, Seq, Option<&gluon_storage::Snapshot>) {
    let (n, sn) = s
        .snaps
        .iter()
        .find(|(_, sn)| sn.seq() == seq)
        .unwrap_or_else(|| panic!("test bug: no snapshot at seq {seq}"));
    (n.clone(), seq, Some(sn))
}

/// The key in three sources, each a chain across key pages: a deeper
/// level (`compact_all`), an L0 table, and the memtable (versions only,
/// no page there).
#[test]
fn a_chain_also_in_l0_and_the_memtable() {
    for values in [Values::Inline, Values::Runs] {
        for cache in rev_util::named::CACHES {
            let ctx = format!("chain in three sources, {values:?}, cache {cache}");
            let mut s = Store::new(&chain_opts(cache, values), &ctx);
            s.neighbours("a/", 50);
            s.snap("before the chain".into());
            let deep = s.chain(HOT, 300, None);
            s.neighbours("z/", 50);
            s.db.compact_all().unwrap();
            let l0 = s.chain(HOT, 300, Some(7));
            s.neighbours("b/", 20);
            s.db.flush().unwrap();
            let mem = s.chain(HOT, 40, Some(5));
            let shape = s.db.shape();
            assert!(
                shape.tables[0] >= 1 && shape.tables.iter().skip(1).any(|&n| n > 0),
                "{ctx}: test bug: shape {:?}",
                shape.tables
            );
            let by_table = s.groups_of(HOT, &ctx);
            assert_eq!(
                by_table.len(),
                2,
                "{ctx}: test bug: the chain in {} tables",
                by_table.len()
            );
            for (n, m) in &by_table {
                let g: std::collections::BTreeSet<u32> = m.values().copied().collect();
                assert!(
                    g.len() >= 2,
                    "{ctx}: test bug: table {n}: the chain in {} pages",
                    g.len()
                );
            }
            let mut reads = vec![{
                let (n, sn) = &s.snaps[0];
                (format!("{n} (below every version)"), sn.seq(), Some(sn))
            }];
            // Tables by number: the deeper level's (written first), then L0's.
            for (seqs, m) in [
                (&deep, by_table.values().next()),
                (&l0, by_table.values().next_back()),
            ] {
                let m = m.unwrap();
                for i in picks(seqs, m) {
                    reads.push(snap_of(&s, seqs[i]));
                }
            }
            for i in [0, 1, mem.len() / 2, mem.len() - 1] {
                reads.push(snap_of(&s, mem[i]));
            }
            reads.push(("latest".into(), s.last, None));
            for r in &reads {
                check_at(&s.db, &s.vm, r, &[HOT, b"b/00000", b"a/00049"], &ctx);
            }
            drop(reads);
            let Store { db, snaps, .. } = s;
            drop(snaps);
            db.close().unwrap();
        }
    }
}

/// The chain as a table's first entry (an older table holds the keys
/// before it) and as a table's last entry (a newer table holds the keys
/// after it).
#[test]
fn a_chain_at_a_tables_first_and_last_entry() {
    for first in [true, false] {
        for cache in rev_util::named::CACHES {
            let ctx = format!(
                "chain at a table's {} entry, cache {cache}",
                if first { "first" } else { "last" }
            );
            let mut s = Store::new(&chain_opts(cache, Values::Inline), &ctx);
            s.neighbours("a/", 100);
            if first {
                s.db.flush().unwrap();
            }
            s.snap("before the chain".into());
            let seqs = s.chain(HOT, 400, Some(9));
            if !first {
                s.db.flush().unwrap();
            }
            s.neighbours("z/", 100);
            s.db.flush().unwrap();
            let by_table = s.groups_of(HOT, &ctx);
            assert_eq!(by_table.len(), 1, "{ctx}: test bug");
            let (&number, m) = by_table.iter().next().unwrap();
            let tables = s.tables(&ctx);
            let (t, geo) = tables
                .iter()
                .find(|(t, _)| t.meta.number == number)
                .expect("test bug: the chain's table");
            if first {
                assert_eq!(
                    t.meta.smallest.as_slice(),
                    HOT,
                    "{ctx}: test bug: first entry"
                );
                assert_eq!(geo.seek_group(HOT), Some(0), "{ctx}: test bug");
            } else {
                assert_eq!(
                    t.meta.largest.as_slice(),
                    HOT,
                    "{ctx}: test bug: last entry"
                );
            }
            let mut reads = vec![{
                let (n, sn) = &s.snaps[0];
                (format!("{n} (below every version)"), sn.seq(), Some(sn))
            }];
            for i in picks(&seqs, m) {
                reads.push(snap_of(&s, seqs[i]));
            }
            reads.push(("latest".into(), s.last, None));
            for r in &reads {
                check_at(&s.db, &s.vm, r, &[HOT, b"a/00099", b"z/00000"], &ctx);
            }
            drop(reads);
            let Store { db, snaps, .. } = s;
            drop(snaps);
            db.close().unwrap();
        }
    }
}

/// A level of several tables in which every key is a chain across key
/// pages: every table boundary of the level lies between two chains, and
/// the reverse walk crosses each, at snapshots inside every key's run.
#[test]
fn chains_at_a_levels_table_boundaries() {
    for cache in rev_util::named::CACHES {
        let ctx = format!("chains at a level's table boundaries, cache {cache}");
        let mut o = chain_opts(cache, Values::Inline);
        o.table_bytes = 16 << 10;
        let mut s = Store::new(&o, &ctx);
        s.snap("before the chains".into());
        let keys: Vec<Vec<u8>> = (0..8).map(|i| format!("h{i:02}").into_bytes()).collect();
        let mut seqs = Vec::new();
        for k in &keys {
            seqs.push(s.chain(k, 200, Some(11)));
        }
        s.db.compact_all().unwrap();
        let tables = s.tables(&ctx);
        let deepest = tables.iter().map(|(t, _)| t.level).max().unwrap();
        let level: Vec<_> = tables.iter().filter(|(t, _)| t.level == deepest).collect();
        assert!(
            deepest >= 1 && level.len() >= 3,
            "{ctx}: test bug: {} tables in L{deepest}",
            level.len()
        );
        for (t, geo) in &level {
            assert!(
                keys.iter()
                    .any(|k| k.as_slice() == t.meta.smallest.as_slice()),
                "{ctx}: test bug: a table starts at {}",
                show(&t.meta.smallest)
            );
            assert!(geo.groups() >= 2, "{ctx}: test bug: a one-page table");
        }
        let mut reads = vec![{
            let (n, sn) = &s.snaps[0];
            (n.clone(), sn.seq(), Some(sn))
        }];
        for ks in &seqs {
            for i in [0, ks.len() / 3, ks.len() - 1] {
                reads.push(snap_of(&s, ks[i]));
            }
        }
        reads.push(("latest".into(), s.last, None));
        let probes: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
        for r in &reads {
            check_at(&s.db, &s.vm, r, &probes, &ctx);
        }
        drop(reads);
        let Store { db, snaps, .. } = s;
        drop(snaps);
        db.close().unwrap();
    }
}
