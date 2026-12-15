//! Slice 049d §4.5 (scans and the trap, design 05 §5.4, §5.6, §5.7): the
//! named tests of `tests/rdel_e2e_scan.rs`, shared with
//! `tests/rdel_e2e_canary.rs` (`LevelFragsFromCursor`).
//!
//! Included by path beside `built.rs` and 049a's utilities:
//!
//! ```ignore
//! #[path = "rdel_e2e_util/scan_cases.rs"]
//! mod scan_cases;
//! ```

#![allow(dead_code)]

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::range_del::FragList;
use gluon_storage::{Db, IterOptions, Options};

use crate::built::{self, Spec, spec};
use crate::rdel_e2e_util::check::{self, At, Cursor, Step};
use crate::rdel_e2e_util::model::{Model, Op, show};
use crate::rdel_e2e_util::ops::succ;
use crate::rdel_e2e_util::{open_ok, small, write};
use crate::rdel_fmt_util::store;

/// Every key and fragment edge of `m`, each key's successor, and the
/// empty key and an `FF` run.
pub fn pool_of(m: &Model) -> Vec<Vec<u8>> {
    let mut p: Vec<Vec<u8>> = m.keys().cloned().collect();
    for r in m.ranges() {
        p.push(r.start.clone());
        if let Some(e) = &r.end {
            p.push(e.clone());
        }
    }
    let succs: Vec<Vec<u8>> = p.iter().filter_map(|k| succ(k)).collect();
    p.extend(succs);
    p.push(Vec::new());
    p.push(vec![0xFF; 8]);
    p.sort();
    p.dedup();
    p
}

/// Fixed step patterns from every pool key, with direction switches,
/// within `[lo, hi)`.
#[track_caller]
pub fn patterns(
    db: &Db,
    m: &Model,
    pool: &[Vec<u8>],
    lo: Option<&[u8]>,
    hi: Option<&[u8]>,
    ctx: &str,
) {
    let at = At::latest(db);
    let want = m.bounded(at.seq, lo, hi);
    for p in pool {
        let pats: [Vec<Step>; 4] = [
            vec![
                Step::Seek(p.clone()),
                Step::Next,
                Step::Next,
                Step::Prev,
                Step::Prev,
                Step::Prev,
                Step::Next,
            ],
            vec![
                Step::SeekForPrev(p.clone()),
                Step::Prev,
                Step::Next,
                Step::Next,
                Step::Prev,
            ],
            vec![Step::Seek(p.clone()), Step::Prev, Step::Next, Step::Next],
            vec![
                Step::SeekForPrev(p.clone()),
                Step::Next,
                Step::Prev,
                Step::Prev,
            ],
        ];
        for (j, pat) in pats.iter().enumerate() {
            let what = format!(
                "{ctx}: pattern {j} from {} in [{}, {})",
                show(p),
                lo.map_or_else(|| "-inf".into(), show),
                hi.map_or_else(|| "inf".into(), show)
            );
            let mut it = check::iter(db, at, lo, hi, &what);
            let mut c = Cursor::new(want.clone(), lo.map(<[u8]>::to_vec));
            for (i, s) in pat.iter().enumerate() {
                s.apply(&mut it, &mut c, &format!("{what}: step {i}"));
            }
        }
    }
}

/// The full check, walks with bounds from every pair of pool keys (bounds
/// inside a span among them), the fixed patterns, and random walks.
#[track_caller]
pub fn everything(db: &Db, m: &Model, ctx: &str) {
    let at = At::latest(db);
    check::full(db, m, at, ctx);
    let pool = pool_of(m);
    for (i, lo) in pool.iter().enumerate() {
        for hi in &pool[i + 1..] {
            check::walks(db, m, at, Some(lo), Some(hi), ctx);
            check::scan(db, m, at, lo, Some(hi), usize::MAX, ctx);
        }
        check::walks(db, m, at, Some(lo), None, ctx);
        check::walks(db, m, at, None, Some(lo), ctx);
    }
    patterns(db, m, &pool, None, None, ctx);
    for (i, lo) in pool.iter().enumerate().step_by(3) {
        if let Some(hi) = pool.get(i + 2) {
            patterns(db, m, &pool, Some(lo), Some(hi), ctx);
        }
    }
    let mut rng = SimRng::new(0x049d_5ca0);
    for _ in 0..20 {
        check::random_walk(db, m, at, &pool, &mut rng, 24, ctx);
    }
}

fn opts(shells: bool) -> Options {
    let mut o = if shells {
        store::shell_opts()
    } else {
        store::opts()
    };
    o.max_open_files = Some(4);
    o
}

/// A fixed case: its name, its tables and its live keys.
pub type TrapCase = (&'static str, Vec<Spec>, Vec<&'static [u8]>);

/// The §5.7 fixed cases: `(name, specs, the live keys)`.
pub fn trap_cases() -> Vec<TrapCase> {
    vec![
        (
            "a: T's fragment [b, m) starts before its first entry g; covered keys deeper in [b, g)",
            vec![
                spec(1, 60)
                    .put(b"g", 51, b"g")
                    .frag(b"b", Some(b"m"), &[50]),
                spec(2, 61)
                    .put(b"a", 10, b"a")
                    .put(b"c", 5, b"c")
                    .put(b"d", 6, b"d")
                    .put(b"e", 7, b"e")
                    .put(b"h", 8, b"h")
                    .put(b"n", 9, b"n"),
            ],
            vec![b"a", b"g", b"n"],
        ),
        (
            "b: the point cursor still in the table before T",
            vec![
                spec(1, 70).put(b"a", 40, b"a").put(b"b", 41, b"b"),
                spec(1, 71)
                    .put(b"k", 51, b"k")
                    .frag(b"c", Some(b"m"), &[50]),
                spec(2, 72)
                    .put(b"b5", 5, b"b5")
                    .put(b"d", 6, b"d")
                    .put(b"e", 7, b"e")
                    .put(b"l", 8, b"l")
                    .put(b"z", 9, b"z"),
            ],
            vec![b"a", b"b", b"b5", b"k", b"z"],
        ),
        (
            "c: T's fragment [c, p) runs past its last entry c while the merge is inside it",
            vec![
                spec(1, 80)
                    .put(b"b", 51, b"b")
                    .put(b"c", 52, b"c")
                    .frag(b"c", Some(b"p"), &[50]),
                spec(1, 81).put(b"q", 53, b"q").put(b"r", 54, b"r"),
                spec(2, 82)
                    .put(b"d", 5, b"d")
                    .put(b"e", 6, b"e")
                    .put(b"o", 7, b"o")
                    .put(b"pp", 8, b"pp")
                    .put(b"s", 9, b"s"),
            ],
            vec![b"b", b"c", b"pp", b"q", b"r", b"s"],
        ),
        (
            "d: an unbounded fragment [c, inf) at the last table of a level",
            vec![
                spec(1, 90).put(b"a", 40, b"a"),
                spec(1, 91).put(b"b", 51, b"b").frag(b"c", None, &[50]),
                spec(2, 92)
                    .put(b"a5", 5, b"a5")
                    .put(b"d", 6, b"d")
                    .put(b"x", 7, b"x")
                    .put(b"zzz", 8, b"zzz")
                    .put(&[0xFF; 8], 9, b"ff"),
            ],
            vec![b"a", b"a5", b"b"],
        ),
        (
            "e: an entry-free table [\"\", inf) alone at L1, a newer key at L0",
            vec![
                spec(0, 95).put(b"m", 60, b"m"),
                spec(1, 96).frag(b"", None, &[50]),
                spec(2, 97)
                    .put(b"", 5, b"empty")
                    .put(b"a", 6, b"a")
                    .put(&[0xFF; 8], 7, b"ff"),
            ],
            vec![b"m"],
        ),
        (
            "f: fragments in two levels, nested, the newer level's entry-free",
            vec![
                spec(1, 100)
                    .frag(b"d", Some(b"f"), &[60])
                    .frag(b"f", Some(b"h"), &[61, 40]),
                spec(2, 101)
                    .put(b"e", 50, b"e")
                    .put(b"g", 45, b"g")
                    .frag(b"a", Some(b"z"), &[30]),
                spec(3, 102)
                    .put(b"b", 10, b"b")
                    .put(b"e", 11, b"e-old")
                    .put(b"i", 12, b"i")
                    .put(b"zz", 13, b"zz"),
            ],
            vec![b"zz"],
        ),
    ]
}

/// §4.5 the trap (§5.7), forward and reverse: each fixed case, Full and
/// shell tables, under `max_open_files = 4`, by `scan`, whole walks with
/// every pair of bounds, step patterns with direction switches inside the
/// covered spans and at their edges, and random walks.
pub fn trap_cases_both_ways() {
    for (name, specs, live) in trap_cases() {
        for shells in [false, true] {
            let ctx = format!("case {name}, shells {shells}");
            let (fs, _) = built::store(&specs, 200);
            let db = store::open(&fs, opts(shells)).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
            let m = built::model(&specs);
            let model_keys: Vec<Vec<u8>> = m.live(m.last).into_iter().map(|(k, _)| k).collect();
            let want: Vec<Vec<u8>> = live.iter().map(|k| k.to_vec()).collect();
            assert_eq!(model_keys, want, "{ctx}: fixture: the model's live keys");
            everything(&db, &m, &ctx);
        }
    }
}

/// The laziness store: L2 holds 20 unmarked tables of 20 keys
/// (`d{t:02}{i:02}`, numbers 300 + t); L1 holds 10 marked entry-free
/// tables (numbers 200 + j), table `j` covering `d{2j:02}10..d{2j:02}15`.
pub fn lazy_specs() -> Vec<Spec> {
    let mut v = Vec::new();
    for j in 0..10u64 {
        let t = 2 * j;
        let s = format!("d{t:02}10");
        let e = format!("d{t:02}15");
        v.push(spec(1, 200 + j).frag(s.as_bytes(), Some(e.as_bytes()), &[1000 + j]));
    }
    for t in 0..20u64 {
        let mut s = spec(2, 300 + t);
        for i in 0..20u64 {
            let k = format!("d{t:02}{i:02}");
            s = s.put(k.as_bytes(), 1 + t * 20 + i, k.as_bytes());
        }
        v.push(s);
    }
    v
}

/// §4.5 laziness: a 100-key scan forward (and a 100-step reverse walk)
/// loads every marked table its walk crosses, and no unmarked table it
/// does not reach: tombstones are looked for only in marked tables. By
/// the load counts, under `max_open_files = 4` with shell tables, after
/// the cache is emptied.
///
/// The walk forward from `d` returns `d0000..` up to the 100th live key,
/// in L2 table 5 (`d05..`); it crosses marked tables 200, 201 and 202
/// (`d00`, `d02`, `d04`). Unmarked tables 307 and above are beyond it
/// (one table of slack after the last key's table, for a cursor that
/// steps on). Reverse: from the end, the 100th live key back is in
/// table 14 (`d14..`); unmarked tables 312 and below are beyond it, and
/// marked tables 207 to 209 are crossed.
pub fn laziness() {
    let specs = lazy_specs();
    let (fs, _) = built::store(&specs, 2000);
    let db = store::open(&fs, opts(true)).unwrap_or_else(|e| panic!("open: {e}"));
    let m = built::model(&specs);
    // Forward.
    db.empty_table_cache();
    let before = db.table_load_counts();
    let got = db.scan(b"d", None, 100).unwrap();
    let want = m.scan(m.last, b"d", None, 100);
    check::assert_pairs(&got, &want, "laziness: scan(d, None, 100)");
    let last = &want[99].0;
    assert!(
        last.starts_with(b"d05"),
        "fixture: the 100th live key {}",
        show(last)
    );
    let after = db.table_load_counts();
    let loads = |n: u64| after.get(&n).copied().unwrap_or(0) - before.get(&n).copied().unwrap_or(0);
    for n in 200..=202u64 {
        assert!(
            loads(n) > 0,
            "forward: marked table {n} crossed by the scan was not loaded"
        );
    }
    for n in 307..320u64 {
        assert_eq!(
            loads(n),
            0,
            "forward: unmarked table {n} beyond the scan's walk was loaded"
        );
    }
    // Reverse.
    db.empty_table_cache();
    let before = db.table_load_counts();
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek_to_last().unwrap();
    let mut keys = Vec::new();
    while it.valid() && keys.len() < 100 {
        keys.push(it.key().unwrap().to_vec());
        if keys.len() < 100 {
            it.prev().unwrap();
        }
    }
    let mut all = m.live(m.last);
    all.reverse();
    let want: Vec<Vec<u8>> = all.into_iter().take(100).map(|(k, _)| k).collect();
    assert_eq!(keys, want, "laziness: 100 steps back from the end");
    assert!(
        keys[99].starts_with(b"d14"),
        "fixture: the 100th key back {}",
        show(&keys[99])
    );
    drop(it);
    let after = db.table_load_counts();
    let loads = |n: u64| after.get(&n).copied().unwrap_or(0) - before.get(&n).copied().unwrap_or(0);
    for n in 207..=209u64 {
        assert!(
            loads(n) > 0,
            "reverse: marked table {n} crossed by the walk was not loaded"
        );
    }
    for n in 300..=312u64 {
        assert_eq!(
            loads(n),
            0,
            "reverse: unmarked table {n} beyond the walk was loaded"
        );
    }
}

/// 1,500 disjoint fragments with 8-byte bounds (as 049a's `big_list`):
/// columns of about 80 KiB.
pub fn big_frags() -> Vec<crate::rdel_fmt_util::Frag> {
    (0..1500u64)
        .map(|i| {
            let s = format!("r{i:06}a");
            let e = format!("r{i:06}b");
            crate::rdel_fmt_util::fr(s.as_bytes(), Some(e.as_bytes()), &[10_000 + i])
        })
        .collect()
}

/// §4.5 charges: a `DbIter` positioned inside a level's covered span
/// holds that level's `Arc<FragList>` (an entry-free L1 table of 1,500
/// fragments) and counts it in the reader-held charge (the metadata
/// share's live bytes), also after the table cache is emptied; once the
/// iterator drops and the cache is emptied again, the live bytes return
/// to what they were before it.
pub fn held_list_is_charged() {
    let frags = big_frags();
    let key_bytes: u64 = frags.iter().map(|f| (f.start.len() + 8) as u64).sum();
    let col = FragList::column_bytes(1500, 1500, key_bytes);
    let mut l1 = spec(1, 400);
    for f in &frags {
        l1 = l1.frag(&f.start, f.end.as_deref(), &f.seqs);
    }
    let mut l2 = spec(2, 401);
    for i in (0..1500u64).step_by(10) {
        l2 = l2
            .put(format!("r{i:06}a5").as_bytes(), 1 + i, b"covered")
            .put(format!("r{i:06}c").as_bytes(), 2 + i, b"live");
    }
    let specs = [l1, l2];
    let (fs, _) = built::store(&specs, 20_000);
    let db = store::open(&fs, opts(true)).unwrap_or_else(|e| panic!("open: {e}"));
    db.empty_table_cache();
    let base = db.memory_usage().metadata.live;
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek(b"r000700a").unwrap();
    assert_eq!(
        it.key(),
        Some(&b"r000700c"[..]),
        "the covered r000700a5 is skipped"
    );
    db.empty_table_cache();
    let held = db.memory_usage().metadata.live;
    assert!(
        held >= base + col,
        "an iterator inside table 400's span holds its list ({col} column bytes): metadata live \
         {held}, before the iterator {base}"
    );
    it.next().unwrap();
    assert_eq!(it.key(), Some(&b"r000710c"[..]), "the next live key");
    drop(it);
    db.empty_table_cache();
    let after = db.memory_usage().metadata.live;
    assert_eq!(
        after, base,
        "the iterator dropped: metadata live returns to {base}"
    );
}

/// §4.5 no tombstones anywhere: no span cursor is built, by `rd_static`
/// false and the memtable flag clear — on a store of puts and deletes in
/// memtables and tables, while a scan and an iterator run. Then a range
/// delete sets the memtable flag, and its flush sets `rd_static`.
pub fn no_tombstones_no_span_cursor() {
    let mut o = small(Background::Inline);
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    let fs = SimFs::new();
    let db = open_ok(&fs, &o, "open");
    let mut m = Model::default();
    for i in 0..200u64 {
        let k = crate::rdel_e2e_util::key(i);
        write(
            &db,
            &mut m,
            &[Op::Put(k, crate::rdel_e2e_util::val("v", i))],
            false,
            "put",
        );
        if i % 7 == 0 {
            write(
                &db,
                &mut m,
                &[Op::Del(crate::rdel_e2e_util::key(i / 2))],
                false,
                "del",
            );
        }
        if i % 50 == 49 {
            db.flush().unwrap();
        }
        if i == 149 {
            db.compact_all().unwrap();
        }
    }
    let it = db.iter(IterOptions::default()).unwrap();
    check::full(&db, &m, At::latest(&db), "no tombstones");
    let s = db.range_del_stats();
    assert!(!s.rd_static, "no tombstones: rd_static set: {s:?}");
    assert!(!s.mem_flag, "no tombstones: the memtable flag set: {s:?}");
    assert!(
        s.tables.is_empty(),
        "no tombstones: tables with fragments: {s:?}"
    );
    assert!(
        s.memtables.iter().all(|&b| b == 0),
        "no tombstones: memtable lists: {s:?}"
    );
    drop(it);
    write(
        &db,
        &mut m,
        &[Op::Range(b"k00010".to_vec(), Some(b"k00020".to_vec()))],
        false,
        "range",
    );
    let s = db.range_del_stats();
    assert!(
        s.mem_flag,
        "after a range delete the memtable flag is set: {s:?}"
    );
    db.flush().unwrap();
    let s = db.range_del_stats();
    assert!(s.rd_static, "after its flush rd_static is set: {s:?}");
    assert!(!s.mem_flag, "the new memtable holds no range delete: {s:?}");
    check::full(&db, &m, At::latest(&db), "after the range delete's flush");
}
