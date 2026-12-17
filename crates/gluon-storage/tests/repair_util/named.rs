//! Slice 059c §4 tests 1 and 6 as named functions: the test files run them
//! (`tests/repair_damage.rs`, `tests/repair_crash.rs`), and
//! `tests/repair_canary.rs` plants a bug (`page::canary::Canary`) under
//! some and requires them to fail (§4 test 11).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::repair::{RepairReport, repair};

use super::{
    Model, N, PAGE, TableInfo, after_value_loss, arc, assert_inputs, assert_layout,
    assert_moved_to_lost, assert_originals_kept, assert_verify_and_compact, assert_whole,
    check_reads, dir, distinct_keys, expected_last_seq, extents, flip, fresh, in_any, inclusive,
    indices_in, key, key_index, live_wal, mid_and_deep, model, opts, parse_page, rd_span, reopen,
    ropts, run_entries_on, run_repair, shape, sim_tables, store_uuid, table_bytes, table_name,
    table_report,
};
use crate::bg_util::{Ev, HookFs, is_log, is_manifest, is_table};

// ───────────────────────────── test 1: damage cases ─────────────────────────────

/// One damage case of §4 test 1: one flipped byte (bit 4) in one part of
/// one table, the manifest intact.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DamageKind {
    /// The middle key page of an L1 table (its group's run pages go with
    /// it).
    KeyPage,
    /// Run page 0 of an L1 group whose values there are the newest.
    RunPage,
    /// The index root of a table with an index of two levels.
    IndexRoot,
    /// The first index level 0 page of that table (not the root).
    IndexPage,
    /// The footer body of an L1+ table without range deletes.
    Footer,
    /// The first filter page of an L1 table.
    Filter,
    /// The first range-delete page of the L1 table with range deletes.
    RangeDelPage,
    /// The directory page of a table's first large extent.
    LargeDir,
    /// The fourth page (a segment page) of that extent.
    LargeSegment,
}

/// A lost key page and what bounds it.
#[derive(Debug, Clone)]
pub struct LostPage {
    pub page: u32,
    /// Entries on the page (every version).
    pub entries: u64,
    /// Its distinct user keys.
    pub keys: Vec<Vec<u8>>,
    /// The previous key page's first key, when that page has two keys or
    /// more (a lost range bounded by the neighbours excludes it).
    pub prev_first: Option<Vec<u8>>,
    /// The next key page's last key, likewise.
    pub next_last: Option<Vec<u8>>,
}

/// What one damage case did and what the tests expect of it.
#[derive(Debug, Clone)]
pub struct Damage {
    pub kind: DamageKind,
    pub what: String,
    /// The table, as it was before the flip.
    pub table: TableInfo,
    /// The table's bytes after the flip.
    pub damaged: Vec<u8>,
    pub lost_page: Option<LostPage>,
    /// Entries whose value the damage took: (key, clean value).
    pub lost_values: Vec<(Vec<u8>, Vec<u8>)>,
    /// The table's range-delete span, when the damage took its section.
    pub rd_span: Option<(Vec<u8>, Option<Vec<u8>>)>,
}

impl Damage {
    /// Key indices whose read the damage may change: the lost page's keys
    /// and the lost range-delete span's.
    pub fn unconstrained(&self) -> BTreeSet<u64> {
        let mut out = BTreeSet::new();
        if let Some(lp) = &self.lost_page {
            out.extend(lp.keys.iter().filter_map(|k| key_index(k)));
        }
        if let Some((s, e)) = &self.rd_span {
            out.extend(indices_in(s, e.as_deref()));
        }
        out
    }

    /// Whether the damage loses anything (`RepairReport::lost`).
    pub fn loses(&self) -> bool {
        self.lost_page.is_some() || !self.lost_values.is_empty() || self.rd_span.is_some()
    }
}

/// Applies `kind` to a table of `fs` (`ts` its tables, read before, with
/// their paths), at rest, and returns what it did.
pub fn damage(fs: &dyn Fs, ts: &[TableInfo], kind: DamageKind) -> Damage {
    let (mid, _deep) = mid_and_deep(ts);
    let mids: Vec<&TableInfo> = ts.iter().filter(|t| t.level == mid).collect();
    let at = |p: u32, off: u64| u64::from(p) * PAGE + off;
    let pick = |what: &str, pred: &dyn Fn(&TableInfo) -> bool| -> TableInfo {
        ts.iter()
            .filter(|t| pred(t))
            .max_by_key(|t| (t.level == mid, t.footer.key_pages))
            .cloned()
            .unwrap_or_else(|| panic!("test bug: no table with {what}; {}", shape(ts)))
    };
    let mut lost_page = None;
    let mut lost_values = Vec::new();
    let mut rd = None;
    let (t, offset, what) = match kind {
        DamageKind::KeyPage => {
            // The middle key page of the largest L1 table; its group's run
            // pages, unreadable without it, go with it.
            let t = pick("an L1 table", &|t| t.level == mid);
            let kps = t.key_pages();
            assert!(
                kps.len() >= 3,
                "test bug: {} has {} key pages",
                t.name,
                kps.len()
            );
            let idx = kps.len() / 2;
            let p = kps[idx].0;
            let kp = parse_page(&t, p);
            let prev = distinct_keys(&parse_page(&t, kps[idx - 1].0));
            let next = distinct_keys(&parse_page(&t, kps[idx + 1].0));
            lost_page = Some(LostPage {
                page: p,
                entries: kp.entries().len() as u64,
                keys: distinct_keys(&kp),
                prev_first: (prev.len() >= 2).then(|| prev[0].clone()),
                next_last: (next.len() >= 2).then(|| next[next.len() - 1].clone()),
            });
            (t, at(p, 0x300), format!("key page {p}"))
        }
        DamageKind::RunPage => {
            let m = model();
            let mut found = None;
            'tables: for t in &mids {
                for (p, run) in t.key_pages() {
                    if run == 0 {
                        continue;
                    }
                    let lost = run_entries_on(t, p, 0);
                    // A value that is its key's newest, with an older
                    // round-0 version in L2 (keys `[1,000, 1,010)` lost
                    // theirs to round 0's range delete): dropping it
                    // instead of a tombstone would show the older one.
                    let newest = lost.iter().any(|(k, v)| {
                        key_index(k).is_some_and(|i| {
                            !(1_000..1_010).contains(&i)
                                && m.get(&i).cloned().flatten().as_ref() == Some(v)
                        })
                    });
                    if newest {
                        found = Some(((*t).clone(), p, lost));
                        break 'tables;
                    }
                }
            }
            let (t, p, lost) = found.unwrap_or_else(|| {
                panic!(
                    "test bug: no L1 group whose run page 0 holds a newest value; {}",
                    shape(ts)
                )
            });
            lost_values = lost;
            (
                t,
                at(p + 1, 0x800),
                format!("run page 0 of the group at key page {p}"),
            )
        }
        DamageKind::IndexRoot | DamageKind::IndexPage => {
            let t = pick("an index of two levels", &|t| t.footer.index_levels >= 2);
            let (root, first) = (t.footer.index_root, t.footer.index_first);
            assert_ne!(
                root, first,
                "test bug: {}'s root is its first index page",
                t.name
            );
            if kind == DamageKind::IndexRoot {
                (t, at(root, 0x100), format!("index root (page {root})"))
            } else {
                (t, at(first, 0x100), format!("index level 0 page {first}"))
            }
        }
        DamageKind::Footer => {
            let t = ts
                .iter()
                .filter(|t| t.level > 0 && t.footer.rd.is_none() && t.has_runs())
                .min_by_key(|t| (t.footer.large_pages, t.level != mid))
                .cloned()
                .unwrap_or_else(|| panic!("test bug: no L1+ table without range deletes"));
            let p = t.footer_page();
            (t, at(p, 0x70), format!("footer body (page {p})"))
        }
        DamageKind::Filter => {
            let t = pick("an L1 table", &|t| t.level == mid);
            let p = t.footer.filter_first;
            assert!(
                !t.filter_pages().is_empty(),
                "test bug: {} has no filter page",
                t.name
            );
            (t, at(p, 0x100), format!("filter page {p}"))
        }
        DamageKind::RangeDelPage => {
            let t = pick("an L1 table with range deletes", &|t| {
                t.level == mid && t.footer.rd.is_some()
            });
            rd = Some(rd_span(&t));
            let p = t.rd_pages().start;
            (t, at(p, 0x10), format!("range-delete page {p}"))
        }
        DamageKind::LargeDir | DamageKind::LargeSegment => {
            let t = pick("a large region", &|t| t.footer.large_pages > 0);
            let all = extents(&t);
            let first = all
                .first()
                .unwrap_or_else(|| panic!("test bug: {} has no large extent", t.name))
                .clone();
            let p = if kind == DamageKind::LargeDir {
                first.pages.start
            } else {
                first.pages.start + 3
            };
            assert!(
                first.pages.contains(&p),
                "test bug: page {p} outside the extent {:?}",
                first.pages
            );
            lost_values = all
                .iter()
                .filter(|e| e.pages.contains(&p))
                .map(|e| (e.key.clone(), e.value.clone()))
                .collect();
            let name = if kind == DamageKind::LargeDir {
                "directory"
            } else {
                "segment"
            };
            (t, at(p, 0x10), format!("large {name} page {p}"))
        }
    };
    let damaged = flip(fs, &t.path, offset);
    Damage {
        kind,
        what: format!("{what} of {} (L{})", t.name, t.level),
        table: t,
        damaged,
        lost_page,
        lost_values,
        rd_span: rd,
    }
}

/// §4 test 1, one case: damage, repair, then `Db::open`. Every key outside
/// the damaged part reads the model; a lost value with a known key reads
/// `None` (or a newer version); the lost key page's keys lie in a reported
/// range; `verify()` is clean, `compact_all` succeeds; the damaged
/// original is in `lost/`; the report's counts match.
pub fn damage_case(kind: DamageKind) {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let uuid = store_uuid(&fs);
    let (records, _) = live_wal(&fs);
    let last_seq = expected_last_seq(&fs);
    let inputs_max = ts.iter().map(|t| t.meta.number).max().unwrap_or(0);
    let d = damage(&fs, &ts, kind);
    let ctx = format!("{kind:?}: {}", d.what);
    let mut originals = table_bytes(&ts);
    originals.insert(d.table.meta.number, d.damaged.clone());

    let r = run_repair(&fs, &ropts(), &ctx);
    let show = format!("{ctx}; report {r:?}");

    // The report.
    assert!(!r.manifest_rebuilt, "{show}: manifest_rebuilt");
    assert!(!r.dry_run, "{show}: dry_run");
    assert!(
        !r.leftover_risk,
        "{show}: leftover_risk with the manifest read"
    );
    assert!(r.left_out.is_empty(), "{show}: tables left out");
    assert_inputs(&r, &ts, true, &show);
    for t in ts.iter().filter(|t| t.meta.number != d.table.meta.number) {
        assert_whole(table_report(&r, t.meta.number, &show), t, &show);
    }
    let tr = table_report(&r, d.table.meta.number, &show);
    let page_entries = d.lost_page.as_ref().map_or(0, |l| l.entries);
    assert_eq!(
        tr.entries_recovered,
        d.table.footer.entries - page_entries - d.lost_values.len() as u64,
        "{show}: entries recovered from the damaged table ({} in it, {page_entries} on the lost \
         page, {} values lost)",
        d.table.footer.entries,
        d.lost_values.len()
    );
    assert_eq!(
        tr.values_lost,
        d.lost_values.len() as u64,
        "{show}: values lost with the key known"
    );
    assert_eq!(
        tr.range_dels_lost,
        d.rd_span.is_some(),
        "{show}: range_dels_lost"
    );
    match &d.lost_page {
        Some(lp) => {
            assert_eq!(
                tr.lost_ranges.len(),
                1,
                "{show}: one lost key page, one lost range"
            );
            for k in &lp.keys {
                assert!(
                    in_any(&tr.lost_ranges, k),
                    "{show}: key {:?} of the lost page is in no lost range",
                    key_index(k)
                );
                assert!(
                    in_any(&r.possible_resurrection, k),
                    "{show}: key {:?} of the lost page is in no possible_resurrection range",
                    key_index(k)
                );
            }
            for (what, k) in [("first", &lp.prev_first), ("last", &lp.next_last)] {
                if let Some(k) = k {
                    assert!(
                        !inclusive(&tr.lost_ranges[0], k),
                        "{show}: the lost range {:?} is not bounded by the neighbouring key \
                         pages: it holds the {what} key {:?} of a neighbour",
                        tr.lost_ranges[0],
                        key_index(k)
                    );
                }
            }
        }
        None => assert!(
            tr.lost_ranges.is_empty(),
            "{show}: lost ranges with no key page lost"
        ),
    }
    match &d.rd_span {
        Some((s, e)) => {
            let covers = r.possible_resurrection.iter().any(|kr| {
                inclusive(kr, s)
                    && match e {
                        Some(e) => kr.upper.as_ref().is_none_or(|u| u >= e),
                        None => kr.upper.is_none(),
                    }
            });
            assert!(
                covers,
                "{show}: no possible_resurrection range covers the lost range-delete span \
                 [{:?}, {:?})",
                key_index(s),
                e.as_deref().and_then(key_index)
            );
        }
        None if d.lost_page.is_none() => assert!(
            r.possible_resurrection.is_empty(),
            "{show}: possible_resurrection with no key page and no range tombstone lost"
        ),
        None => {}
    }
    assert_eq!(r.lost(), d.loses(), "{show}: lost()");
    assert_eq!(r.wal.records_merged, records, "{show}: WAL records merged");
    assert_eq!(r.wal.bytes_lost, 0, "{show}: WAL bytes lost");
    assert_eq!(r.last_seq, last_seq, "{show}: last_seq");

    // The files.
    assert_moved_to_lost(&fs, &r, &originals, &show);
    assert_layout(&fs, &r, uuid, inputs_max, &show);

    // The reads.
    let m = model();
    let lost: BTreeMap<u64, Vec<u8>> = d
        .lost_values
        .iter()
        .map(|(k, v)| (key_index(k).expect("a fixture key"), v.clone()))
        .collect();
    let free = d.unconstrained();
    let want = |i: u64| match lost.get(&i) {
        Some(clean) => after_value_loss(m, i, clean),
        None => m.get(&i).cloned().flatten(),
    };
    let skip = |i: u64| free.contains(&i);
    let db = reopen(&fs, &ctx);
    check_reads(&db, &want, &skip, &format!("{ctx}: after repair"));
    let s = db
        .put(b"after-repair", b"v")
        .unwrap_or_else(|e| panic!("{ctx}: put after repair: {e}"));
    assert!(
        s > r.last_seq,
        "{ctx}: new seq {s} not above last_seq {}",
        r.last_seq
    );
    assert_verify_and_compact(&db, &ctx);
    check_reads(&db, &want, &skip, &format!("{ctx}: after compact_all"));
    db.close()
        .unwrap_or_else(|e| panic!("{ctx}: close after repair: {e}"));
}

/// §4 test 1, index root (the canary `RepairTrustsIndex` must fail it).
pub fn damage_index_root() {
    damage_case(DamageKind::IndexRoot);
}

/// §4 test 1, run page (the canary `RepairSkipsTombstone` must fail it:
/// the lost value's older round-0 version in L2 would read).
pub fn damage_run_page() {
    damage_case(DamageKind::RunPage);
}

// ───────────────────────────── test 6: crash safety ─────────────────────────────

/// A mutating file-system event of the reference repair.
#[derive(Debug, Clone)]
pub enum Op {
    Create(PathBuf),
    Append(PathBuf),
    Sync(PathBuf),
    Rename(PathBuf, PathBuf),
    Remove(PathBuf),
    SyncDir(PathBuf),
    SyncFile(PathBuf),
}

impl Op {
    fn of(ev: &Ev<'_>) -> Option<Op> {
        Some(match *ev {
            Ev::Create(p) => Op::Create(p.to_path_buf()),
            Ev::Append { path, .. } => Op::Append(path.to_path_buf()),
            Ev::Sync(p) => Op::Sync(p.to_path_buf()),
            Ev::Rename(a, b) => Op::Rename(a.to_path_buf(), b.to_path_buf()),
            Ev::Remove(p) => Op::Remove(p.to_path_buf()),
            Ev::SyncDir(p) => Op::SyncDir(p.to_path_buf()),
            Ev::SyncFile(p) => Op::SyncFile(p.to_path_buf()),
            Ev::Open(_) | Ev::Read { .. } => return None,
        })
    }

    fn touches_lost(&self) -> bool {
        let lost = dir().join("lost");
        let tmp = dir().join("LOST.tmp");
        let hit = |p: &Path| p.starts_with(&lost) || p == tmp;
        match self {
            Op::Rename(a, b) => hit(a) || hit(b),
            Op::Create(p)
            | Op::Append(p)
            | Op::Sync(p)
            | Op::Remove(p)
            | Op::SyncDir(p)
            | Op::SyncFile(p) => hit(p),
        }
    }
}

/// The store the crash tests repair: the fixture with a key page of an L1
/// table damaged (so the old and the repaired store differ), and a
/// reference repair of a copy, without a crash, with its file-system
/// events.
pub struct CrashBase {
    pub fs: SimFs,
    pub damage: Damage,
    /// Every original table's bytes (the damaged one as damaged).
    pub originals: BTreeMap<u64, Vec<u8>>,
    pub reference: RepairReport,
    /// (mutating operations before it, the event).
    pub events: Vec<(u64, Op)>,
    /// Mutating operations of the whole reference repair.
    pub total_ops: u64,
}

fn build_crash_base() -> CrashBase {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let d = damage(&fs, &ts, DamageKind::KeyPage);
    let mut originals = table_bytes(&ts);
    originals.insert(d.table.meta.number, d.damaged.clone());

    let twin = fs.fork();
    let hook = HookFs::over(&twin);
    let events: Arc<Mutex<Vec<(u64, Op)>>> = Arc::new(Mutex::new(Vec::new()));
    let base = twin.mutating_ops();
    {
        let (sim, ev) = (twin.clone(), Arc::clone(&events));
        hook.set_hook(move |e| {
            if let Some(op) = Op::of(e) {
                let n = sim.mutating_ops() - base;
                ev.lock().unwrap_or_else(|p| p.into_inner()).push((n, op));
            }
            Ok(())
        });
    }
    let fsd: Arc<dyn Fs> = hook.clone();
    let reference = repair(fsd, dir(), &ropts()).unwrap_or_else(|e| {
        panic!(
            "crash base ({}): the reference repair (no crash) returned Err: {e:?}",
            d.what
        )
    });
    hook.clear_hook();
    let total_ops = twin.mutating_ops() - base;
    let events = events.lock().unwrap_or_else(|p| p.into_inner()).clone();
    CrashBase {
        fs,
        damage: d,
        originals,
        reference,
        events,
        total_ops,
    }
}

/// The crash base, built once per test binary (and once per planted
/// canary: a canary changes the repair).
pub fn crash_base() -> CrashBase {
    #[cfg(gluon_canary)]
    {
        build_crash_base()
    }
    #[cfg(not(gluon_canary))]
    {
        static B: std::sync::OnceLock<CrashBase> = std::sync::OnceLock::new();
        let b = B.get_or_init(build_crash_base);
        CrashBase {
            fs: b.fs.fork(),
            damage: b.damage.clone(),
            originals: b.originals.clone(),
            reference: b.reference.clone(),
            events: b.events.clone(),
            total_ops: b.total_ops,
        }
    }
}

/// The cut points at each step of the install order (§2.6), from the
/// reference repair's events: each as (label, cut), where a cut of `x`
/// lets `x` mutating operations through and fails the next.
pub fn install_points(b: &CrashBase) -> Vec<(String, u64)> {
    let ev = &b.events;
    let d = dir().to_path_buf();
    let current = d.join("CURRENT");
    let in_dir = |p: &Path| p.parent() == Some(d.as_path());
    let pos = |from: usize, pred: &dyn Fn(&Op) -> bool| -> Option<usize> {
        ev.iter()
            .skip(from)
            .position(|(_, o)| pred(o))
            .map(|i| i + from)
    };
    let first_out = pos(
        0,
        &|o| matches!(o, Op::Create(p) if is_table(p) && in_dir(p)),
    );
    let switch = pos(0, &|o| matches!(o, Op::Rename(_, to) if *to == current));
    let Some(switch) = switch else {
        panic!(
            "the reference repair never renamed onto CURRENT (§2.6 step 3); events: {:?}",
            ev.iter().map(|(_, o)| o).collect::<Vec<_>>()
        )
    };
    let mut steps: Vec<(&str, Option<usize>)> = vec![
        ("first output table created", first_out),
        (
            "outputs' directory sync",
            first_out.and_then(|f| pos(f, &|o| matches!(o, Op::SyncDir(p) if *p == d))),
        ),
        (
            "new WAL segment created",
            pos(0, &|o| matches!(o, Op::Create(p) if is_log(p))),
        ),
        (
            "new manifest created",
            pos(0, &|o| matches!(o, Op::Create(p) if is_manifest(p))),
        ),
        (
            "CURRENT.tmp created",
            pos(
                0,
                &|o| matches!(o, Op::Create(p) if p.file_name().is_some_and(|n| n == "CURRENT.tmp")),
            ),
        ),
        ("CURRENT switched", Some(switch)),
        (
            "commit directory sync",
            pos(switch, &|o| matches!(o, Op::SyncDir(p) if *p == d)),
        ),
        ("first move to lost/", pos(0, &|o| o.touches_lost())),
    ];
    // Halfway through the moves.
    let moves: Vec<usize> = ev
        .iter()
        .enumerate()
        .filter(|(_, (_, o))| o.touches_lost())
        .map(|(i, _)| i)
        .collect();
    if moves.len() > 2 {
        steps.push(("halfway through the moves", Some(moves[moves.len() / 2])));
    }
    let mut out: Vec<(String, u64)> = Vec::new();
    let mut seen = BTreeSet::new();
    for (label, i) in steps {
        let Some(i) = i else { continue };
        let x = ev[i].0;
        for (cut, when) in [(x, "before"), (x + 1, "after")] {
            if cut <= b.total_ops && seen.insert(cut) {
                out.push((
                    format!("{when} {label} (cut after {cut} of {} ops)", b.total_ops),
                    cut,
                ));
            }
        }
    }
    if seen.insert(b.total_ops) {
        out.push((format!("after the last op ({})", b.total_ops), b.total_ops));
    }
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum After {
    Old,
    Repaired,
}

/// After a crash: `Db::open` succeeds and gives the old store or a
/// repaired one; every key outside the damaged page reads the model (the
/// damaged page's keys read without error in a repaired store); every
/// original table is in the directory or in `lost/`.
#[track_caller]
pub fn check_crashed(fs: &SimFs, b: &CrashBase, ctx: &str) -> After {
    // The version the open recovers, read first: an `Inline` open may
    // compact.
    let st = gluon_storage::manifest::recover(&arc(fs), dir())
        .unwrap_or_else(|e| panic!("{ctx}: the manifest after the crash does not recover: {e}"));
    let db = gluon_storage::Db::open(arc(fs), dir(), opts())
        .unwrap_or_else(|e| panic!("{ctx}: Db::open after the crash: {e}"));
    let numbers: BTreeSet<u64> = st.levels.iter().flatten().map(|m| m.number).collect();
    let originals: BTreeSet<u64> = b.originals.keys().copied().collect();
    let max_orig = originals.iter().copied().max().unwrap_or(0);
    let non_empty: Vec<usize> = st
        .levels
        .iter()
        .enumerate()
        .filter(|(_, l)| !l.is_empty())
        .map(|(i, _)| i)
        .collect();
    let after = if numbers == originals {
        After::Old
    } else if non_empty.len() == 1 && non_empty[0] >= 1 && numbers.iter().all(|&n| n > max_orig) {
        After::Repaired
    } else {
        panic!(
            "{ctx}: the store is neither the old one ({} tables) nor a repaired one: tables {:?} \
             in levels {non_empty:?}",
            originals.len(),
            numbers.iter().map(|n| table_name(*n)).collect::<Vec<_>>()
        )
    };
    let m: &Model = model();
    let free = b.damage.unconstrained();
    let ctx2 = format!("{ctx} ({after:?})");
    match after {
        After::Repaired => check_reads(
            &db,
            &|i| m.get(&i).cloned().flatten(),
            &|i| free.contains(&i),
            &ctx2,
        ),
        After::Old => {
            // The damaged page's keys may read Corruption in the old store.
            for i in (0..N).filter(|i| !free.contains(i)) {
                let got = db
                    .get(&key(i))
                    .unwrap_or_else(|e| panic!("{ctx2}: get of key {i}: {e}"));
                assert!(
                    got == m.get(&i).cloned().flatten(),
                    "{ctx2}: key {i} reads wrong"
                );
            }
        }
    }
    db.close()
        .unwrap_or_else(|e| panic!("{ctx2}: close after the crash: {e}"));
    assert_originals_kept(&*arc(fs), &b.originals, &ctx2);
    after
}

/// What two repairs of the same store must agree on (output numbers and
/// `lost/` names aside: a crash's leftovers move them).
fn summary(r: &RepairReport) -> String {
    let tables: Vec<_> = r
        .tables
        .iter()
        .map(|t| {
            (
                t.number,
                t.level,
                t.entries_recovered,
                t.values_lost,
                t.lost_ranges.clone(),
                t.range_dels_lost,
            )
        })
        .collect();
    format!(
        "rebuilt {} leftover {} tables {tables:?} wal {:?} left_out {} resurrection {:?} \
         last_seq {} lost {}",
        r.manifest_rebuilt,
        r.leftover_risk,
        r.wal,
        r.left_out.len(),
        r.possible_resurrection,
        r.last_seq,
        r.lost()
    )
}

/// Mutating operations a repair of `fs` takes (on a fork).
fn repair_ops(fs: &SimFs, ctx: &str) -> u64 {
    let f = fs.fork();
    let before = f.mutating_ops();
    repair(arc(&f), dir(), &ropts())
        .unwrap_or_else(|e| panic!("{ctx}: a dry count of the repair's ops returned Err: {e:?}"));
    (f.mutating_ops() - before).max(1)
}

/// Up to `cycles` crash cycles on a copy of the base: a repair cut after a
/// number of mutating operations (`first` for the first cycle, else drawn
/// below what a repair of the image takes), a crash of `kind` (else drawn),
/// and the checks of [`check_crashed`]. Once the store is repaired the run
/// ends; if it is still the old one after the last cycle, a repair without
/// a crash must give the reference's result.
pub fn crash_run(
    b: &CrashBase,
    first: Option<u64>,
    kind: Option<CrashKind>,
    seed: u64,
    cycles: u32,
    ctx: &str,
) {
    let mut r = SimRng::new(seed ^ 0x059C_C4A5);
    let mut fs = b.fs.fork();
    let mut hist: Vec<String> = Vec::new();
    for cycle in 0..cycles {
        let cut = match (cycle, first) {
            (0, Some(c)) => c,
            _ => 1 + r.below(repair_ops(&fs, ctx)),
        };
        let k = kind.unwrap_or(if r.chance(1, 2) {
            CrashKind::PowerLoss
        } else {
            CrashKind::Process
        });
        fs.cut_power_after(cut);
        let res = repair(arc(&fs), dir(), &ropts());
        let _ = fs.take_cut();
        hist.push(format!(
            "cut after {cut} ops ({}), {k:?}",
            match &res {
                Ok(_) => "repair Ok".to_owned(),
                Err(e) => format!("repair Err: {e}"),
            }
        ));
        let image = fs.crash(k, &mut r);
        fs = image;
        let c = format!("{ctx}, cycle {cycle}, after {hist:?}");
        if check_crashed(&fs, b, &c) == After::Repaired {
            return;
        }
    }
    let c = format!("{ctx}, a repair without a crash after {hist:?}");
    let again = run_repair(&fs, &ropts(), &c);
    assert_eq!(
        summary(&again),
        summary(&b.reference),
        "{c}: a repair after a crash before the commit point gives another result"
    );
    assert_eq!(
        check_crashed(&fs, b, &c),
        After::Repaired,
        "{c}: the store is not the repaired one"
    );
}

/// §4 test 6, deterministic part: a crash before and after each step of
/// the install order, power loss and process crash (the canary
/// `RepairMovesBeforeCommit` must fail it).
pub fn crash_at_each_install_step() {
    let b = crash_base();
    let points = install_points(&b);
    for (n, (label, cut)) in points.iter().enumerate() {
        for kind in [CrashKind::PowerLoss, CrashKind::Process] {
            crash_run(
                &b,
                Some(*cut),
                Some(kind),
                n as u64,
                1,
                &format!("{kind:?} {label}"),
            );
        }
    }
}
