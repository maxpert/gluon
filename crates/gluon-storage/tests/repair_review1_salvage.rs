//! What repair salvages from damaged tables.
//!
//! - **Footer damage**
//!   ([`footer_damage_on_an_l0_range_delete_table_loses_nothing`],
//!   [`footer_damage_on_an_l1_range_delete_table_loses_nothing`]): the footer
//!   body of a table with range tombstones damaged, the manifest intact. Every
//!   fragment is still salvaged (the index pages after the section are not a
//!   gap): the table is salvaged whole, `range_dels_lost` and `lost()` are
//!   false, `possible_resurrection` is empty, and the repaired store reads the
//!   model exactly; `verify()` is clean and `compact_all` succeeds.
//! - **Two copies of an entry** (the manifest-lost path): an obsolete
//!   compaction input `A` (an L0 table, its file put back after the compaction
//!   that rewrote it) and the newer tables `B` both hold the same (key, seq)
//!   entries. One run page of one copy is damaged; the other copy is intact.
//!   On equal (key, seq), the intact copy wins: every key whose newest entry
//!   has an intact copy reads its value.
//!   - The damaged copy in `B`
//!     ([`intact_leftover_copy_wins_over_a_damaged_newer_table`]): `B`'s
//!     cursor comes first, and its lost copy must not become a tombstone that
//!     drops `A`'s.
//!   - The damaged copy in `A`
//!     ([`intact_newer_copy_wins_over_a_damaged_leftover`]): fails if the tie
//!     goes to the later cursor.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_util;
mod verify_util;

use std::collections::{BTreeMap, BTreeSet};

use gluon_storage::Db;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::page::{PAGE_SIZE, ValueLoc};

use repair_review1_util::put_file;
use repair_util::{
    PAGE, TableInfo, arc, assert_verify_and_compact, assert_whole, check_reads, dir, fill, flip,
    key, key_index, model, opts, parse_page, reopen, ropts, run_repair, sim_tables, table_report,
};

// ───────────────────────────── footer damage ─────────────────────────────

fn footer_case(level0: bool) {
    let fs = repair_util::fresh();
    let ts = sim_tables(&fs);
    let t = ts
        .iter()
        .filter(|t| t.footer.rd.is_some() && (t.level == 0) == level0)
        .max_by_key(|t| t.footer.key_pages)
        .cloned()
        .unwrap_or_else(|| {
            panic!(
                "test bug: no {} table with range deletes; {}",
                if level0 { "L0" } else { "L1+" },
                repair_util::shape(&ts)
            )
        });
    let p = t.footer_page();
    flip(&*arc(&fs), &t.path, u64::from(p) * PAGE + 0x70);
    let ctx = format!(
        "footer body (page {p}) of {} (L{}, {} range tombstones) damaged",
        t.name,
        t.level,
        t.footer.rd.map_or(0, |r| r.fragments)
    );
    let r = run_repair(&fs, &ropts(), &ctx);
    let show = format!("{ctx}; report {r:?}");
    let tr = table_report(&r, t.meta.number, &show);
    assert!(
        !tr.range_dels_lost,
        "{show}: range_dels_lost although every fragment was salvaged"
    );
    assert_whole(tr, &t, &show);
    assert!(
        r.possible_resurrection.is_empty(),
        "{show}: possible_resurrection {:?}",
        r.possible_resurrection
    );
    assert!(!r.lost(), "{show}: lost() with only a footer damaged");

    let db = reopen(&fs, &ctx);
    let m = model();
    let none = BTreeSet::<u64>::new();
    check_reads(
        &db,
        &|i| m.get(&i).cloned().flatten(),
        &|i| none.contains(&i),
        &ctx,
    );
    assert_verify_and_compact(&db, &ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

#[test]
fn footer_damage_on_an_l0_range_delete_table_loses_nothing() {
    footer_case(true);
}

#[test]
fn footer_damage_on_an_l1_range_delete_table_loses_nothing() {
    footer_case(false);
}

// ───────────────────────────── a leftover compaction input ─────────────────────────────

const KEYS: u64 = 800;

fn dup_val(i: u64) -> Vec<u8> {
    fill(
        i ^ 0x059C_0303,
        if i.is_multiple_of(3) { 3_000 } else { 1_500 },
    )
}

/// The store with a leftover: `a` (L0, rewritten by a compaction, its file
/// put back), `bs` (the version's tables after that compaction), and the
/// model (every key's one value).
struct Dup {
    fs: SimFs,
    a: TableInfo,
    bs: Vec<TableInfo>,
    model: BTreeMap<u64, Vec<u8>>,
}

fn dup_store() -> Dup {
    let fs = SimFs::new();
    let db = Db::open(arc(&fs), dir(), opts()).expect("test: open");
    let mut model = BTreeMap::new();
    let mut round = |parity: u64| {
        let mut b = gluon_storage::WriteBatch::new();
        for i in (0..KEYS).filter(|i| i % 2 == parity) {
            b.put(&key(i), &dup_val(i));
            model.insert(i, dup_val(i));
            if b.len() >= 50 {
                db.write(&b, false).expect("test: write");
                b = gluon_storage::WriteBatch::new();
            }
        }
        if !b.is_empty() {
            db.write(&b, false).expect("test: write");
        }
        db.flush().expect("test: flush");
    };
    round(0);
    db.compact_all().expect("test: compact_all");
    round(1);
    let l0: Vec<TableInfo> = sim_tables(&fs)
        .into_iter()
        .filter(|t| t.level == 0)
        .collect();
    assert_eq!(l0.len(), 1, "test bug: want one L0 table");
    let a = l0[0].clone();
    db.compact_all().expect("test: compact_all");
    db.close().expect("test: close");
    let bs = sim_tables(&fs);
    assert!(
        bs.iter().all(|t| t.meta.number != a.meta.number) && !fs.exists(&a.path),
        "test bug: the compaction kept {} instead of rewriting it",
        a.name
    );
    put_file(&*arc(&fs), &a.path, &a.bytes);
    Dup { fs, a, bs, model }
}

/// Every (key, seq) of a table.
fn entries(t: &TableInfo) -> BTreeSet<(Vec<u8>, u64)> {
    let mut out = BTreeSet::new();
    for (p, _) in t.key_pages() {
        for e in parse_page(t, p).entries() {
            out.insert((e.key.clone(), e.seq));
        }
    }
    out
}

/// The entries of key page `p` of `t` whose run value touches run page 0
/// of its group: (key, seq, value).
fn on_run_page_0(t: &TableInfo, p: u32) -> Vec<(Vec<u8>, u64, Vec<u8>)> {
    let run_at = (p as usize + 1) * PAGE_SIZE;
    let mut out = Vec::new();
    for e in parse_page(t, p).entries() {
        if let ValueLoc::Run { start, end } = e.value {
            let (a, b) = (start as usize, end as usize);
            if a < PAGE_SIZE {
                out.push((
                    e.key.clone(),
                    e.seq,
                    t.bytes[run_at + a..run_at + b].to_vec(),
                ));
            }
        }
    }
    out
}

/// Damages run page 0 of a group of one copy (`in_leftover`: of `a`, else
/// of a `b` table) holding a newest value whose (key, seq) the other copy
/// holds too; repairs on the manifest-lost path; checks the reads.
fn duplicate_case(in_leftover: bool) {
    let d = dup_store();
    let a_entries = entries(&d.a);
    let b_entries: BTreeSet<(Vec<u8>, u64)> = d.bs.iter().flat_map(entries).collect();
    let shared_count = a_entries.intersection(&b_entries).count();
    assert!(
        shared_count * 2 >= a_entries.len(),
        "test bug: the compaction did not keep A's (key, seq): {shared_count} of {} shared",
        a_entries.len()
    );
    let (damaged, other): (Vec<&TableInfo>, &BTreeSet<(Vec<u8>, u64)>) = if in_leftover {
        (vec![&d.a], &b_entries)
    } else {
        (d.bs.iter().collect(), &a_entries)
    };
    // The first group whose run page 0 holds a newest value the other copy
    // holds too.
    let mut pick = None;
    'find: for t in damaged {
        for (p, run) in t.key_pages() {
            if run == 0 {
                continue;
            }
            let es = on_run_page_0(t, p);
            let dup = es.iter().any(|(k, s, v)| {
                other.contains(&(k.clone(), *s))
                    && key_index(k).is_some_and(|i| d.model.get(&i) == Some(v))
            });
            if dup {
                pick = Some((t.clone(), p, es));
                break 'find;
            }
        }
    }
    let (t, p, es) = pick.unwrap_or_else(|| panic!("test bug: no group to damage"));
    flip(&*arc(&d.fs), &t.path, u64::from(p + 1) * PAGE + 0x800);
    // Keys whose lost entry has no intact copy may read anything.
    let free: BTreeSet<u64> = es
        .iter()
        .filter(|(k, s, _)| !other.contains(&(k.clone(), *s)))
        .filter_map(|(k, _, _)| key_index(k))
        .collect();
    let dup_keys: Vec<u64> = es
        .iter()
        .filter(|(k, s, _)| other.contains(&(k.clone(), *s)))
        .filter_map(|(k, _, _)| key_index(k))
        .collect();
    let ctx = format!(
        "run page 0 of the group at key page {p} of {} ({}) damaged; leftover {}; keys with an \
         intact copy there {dup_keys:?}",
        t.name,
        if in_leftover {
            "the obsolete leftover"
        } else {
            "a newer table"
        },
        d.a.name
    );

    let mut ro = ropts();
    ro.rebuild_manifest = true;
    let r = run_repair(&d.fs, &ro, &ctx);
    let show = format!("{ctx}; report {r:?}");
    assert!(r.manifest_rebuilt, "{show}: manifest_rebuilt");
    let db = reopen(&d.fs, &ctx);
    for &i in &dup_keys {
        let got = db
            .get(&key(i))
            .unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}"));
        assert!(
            got.as_ref() == d.model.get(&i),
            "{show}: key {i} reads {:?} B, want its intact copy's {} B (on equal (key, \
             seq) the intact copy wins)",
            got.as_ref().map(Vec::len),
            d.model.get(&i).map_or(0, Vec::len)
        );
    }
    let mut wrong = Vec::new();
    for i in 0..KEYS {
        let got = db
            .get(&key(i))
            .unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}"));
        if !free.contains(&i) && got.as_ref() != d.model.get(&i) {
            wrong.push(i);
        }
    }
    assert!(
        wrong.is_empty(),
        "{show}: keys outside the damaged part read wrong: {wrong:?}"
    );
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    table_report(&r, t.meta.number, &show);
}

#[test]
fn intact_leftover_copy_wins_over_a_damaged_newer_table() {
    duplicate_case(false);
}

#[test]
fn intact_newer_copy_wins_over_a_damaged_leftover() {
    duplicate_case(true);
}
