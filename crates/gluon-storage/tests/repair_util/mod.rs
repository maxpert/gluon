//! Shared support for slice 059c's tests (`tests/repair_*.rs`,
//! `the design notes`): offline repair.
//!
//! # The fixture ([`fixture`])
//!
//! The POC's store (`the design notes`),
//! built once per test binary on a `SimFs` and forked per test, closed
//! cleanly, with a model of the newest visible value of every key:
//!
//! - **Deepest level (L2):** round 0, every key `0..6,000` (44-byte keys,
//!   `verify_util::key`), values of 200, 700, 1,500 and 3,000 bytes (inline
//!   and run values) and 70,000 bytes for `i % 997 == 13` (the large
//!   region); a range delete `[1,000, 1,010)`; `compact_all`.
//! - **L1:** round 1, puts `i % 4 == 1`, point deletes `i % 11 == 3`, a range
//!   delete `[2,000, 2,100)`; `compact`.
//! - **L0:** round 2, puts `i % 2 == 0` (200-byte values: about 200 key
//!   pages, so an index of two levels), point deletes `i % 13 == 5`, a
//!   range delete `[3,000, 3,050)`; `flush`.
//! - **Live WAL only:** round 3, synced: puts `i % 50 == 0`, point deletes
//!   `i % 97 == 1`, a range delete `[4,000, 4,010)`.
//!
//! [`check_fixture`] checks every property the tests need (three levels,
//! range-delete sections in L0 and L1, a large region, run pages, an index
//! of two levels, live WAL records), so a fixture that drifts fails loudly.
//!
//! # Decisions the spec left open (see the slice report)
//!
//! - **Which budget** (§2.4, §4.7, §4.9): repair's working memory is
//!   charged to the background share of `RepairOptions::open`
//!   (`budget::background_reserve`): the merge is a compaction, and the
//!   whole budget (256 MiB at least) could not be exceeded by a test store
//!   of reasonable size.
//! - **[`KeyRange`] bounds** are both inclusive, `None` unbounded.
//! - **Counts:** `entries_recovered` counts point entries salvaged whole
//!   (key, seq and value); an entry whose value was lost counts in
//!   `values_lost` only; the entries of a lost key page in neither. So for
//!   each table `entries_recovered + values_lost + lost page entries =
//!   footer.entries`.
//! - **"Nothing lost":** damage to a table's index, filter or footer (the
//!   manifest intact) loses no entry: `lost()` is false and
//!   `possible_resurrection` empty. A run-page or large-extent loss makes
//!   tombstones, which resurrect nothing: `possible_resurrection` stays
//!   empty, `lost()` is true.
//! - **The output level:** one level at least 1, every other level empty;
//!   which one is not pinned.
//! - **`lost_name`:** every input table of a real run is moved, so each
//!   `TableRepair::lost_name` is `Some` and `lost/<name>` holds the
//!   original's bytes; a dry run reports the same names.

#![allow(dead_code)]

pub mod json;
pub mod named;

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::page::{
    Cutoffs, KeyPage, LargeRef, PAGE_SIZE, PageBuf, TableContext, ValueLoc, parse_key_page,
    read_large,
};
use gluon_storage::repair::{KeyRange, RepairOptions, RepairReport, TableRepair, repair};
use gluon_storage::{Db, Options, WriteBatch};

pub use crate::verify_util::{
    PAGE, TableInfo, arc, dir, fill, key, rewrite, sim_tables, state, table_name,
};

/// Keys of the fixture: `key(0..N)`.
pub const N: u64 = 6_000;

/// The newest visible value of every key index (`None`: deleted).
pub type Model = BTreeMap<u64, Option<Vec<u8>>>;

// ───────────────────────────── seeds ─────────────────────────────

/// `GLUON_CRASH_SEED` replays one seed; otherwise `0..GLUON_CRASH_SEEDS`
/// (default `default`, at most 20: Small). Every failure names its seed.
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_CRASH_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_CRASH_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

// ───────────────────────────── options and data ─────────────────────────────

/// The POC's options: `Inline` background, 512 KiB tables, L1 target
/// 4 MiB (so round 0 lands in L2), no `RESERVE` file.
pub fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 16 << 20;
    o.wal_segment_bytes = 4 << 20;
    o.table_bytes = 512 << 10;
    o.level_base_bytes = 4 << 20;
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 16;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o.value_layout = crash_ilv_layout();
    o
}

/// Slice CC (IL9+IL10 minor 7): `GLUON_CRASH_ILV=<max_back>` builds the
/// fixture and repairs under `Interleaved { max_back }` (so
/// `tests/repair_crash.rs` crashes repairs of ILV tables); unset, `Runs`,
/// as before. `switch` (the other crash suites' per-cycle mode) has no
/// cycles to switch here: it is `Interleaved { max_back: 4 }`.
pub fn crash_ilv_layout() -> gluon_storage::db::ValueLayout {
    use gluon_storage::db::ValueLayout;
    match std::env::var("GLUON_CRASH_ILV") {
        Ok(s) if s.trim() == "switch" => ValueLayout::Interleaved { max_back: 4 },
        Ok(s) => ValueLayout::Interleaved {
            max_back: s
                .trim()
                .parse()
                .expect("GLUON_CRASH_ILV must be a max_back (1..=16) or `switch`"),
        },
        Err(_) => ValueLayout::Runs,
    }
}

/// A real repair with [`opts`].
pub fn ropts() -> RepairOptions {
    RepairOptions::new(opts())
}

/// The value of key `i` written in round `round` (the POC's, but 200
/// bytes in round 2).
pub fn val(i: u64, round: u64) -> Vec<u8> {
    let len = if round == 0 && i % 997 == 13 {
        70_000
    } else if round == 2 {
        200
    } else {
        [200usize, 700, 1_500, 3_000][((i + round) % 4) as usize]
    };
    fill(i.wrapping_mul(0x9E37) ^ (round << 40), len)
}

/// The index `i` of a fixture key (`key(i)` is `key{i:08}-...`).
pub fn key_index(k: &[u8]) -> Option<u64> {
    let digits = k.get(3..11)?;
    if !k.starts_with(b"key") || !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(digits).ok()?.parse().ok()
}

#[allow(clippy::too_many_arguments)]
fn write_round(
    db: &Db,
    m: &mut Model,
    round: u64,
    put: impl Fn(u64) -> bool,
    del: impl Fn(u64) -> bool,
    range: (u64, u64),
    sync: bool,
) {
    let mut b = WriteBatch::new();
    for i in (0..N).filter(|&i| put(i)) {
        b.put(&key(i), &val(i, round));
        m.insert(i, Some(val(i, round)));
        if b.len() >= 50 {
            db.write(&b, sync).expect("fixture: write");
            b = WriteBatch::new();
        }
    }
    for i in (0..N).filter(|&i| del(i)) {
        b.delete(&key(i));
        m.insert(i, None);
        if b.len() >= 50 {
            db.write(&b, sync).expect("fixture: write");
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, sync).expect("fixture: write");
    }
    db.delete_range(&key(range.0), Some(&key(range.1)))
        .expect("fixture: delete_range");
    for i in range.0..range.1 {
        m.insert(i, None);
    }
}

/// Builds the fixture store (module docs) in `dir` of `fs`, closes it, and
/// returns its model.
pub fn build_store(fs: Arc<dyn Fs>, dir: &Path) -> Model {
    let db = Db::open(fs, dir, opts()).expect("fixture: open");
    let mut m = Model::new();
    write_round(&db, &mut m, 0, |_| true, |_| false, (1_000, 1_010), false);
    db.flush().expect("fixture: flush");
    db.compact_all().expect("fixture: compact_all");
    write_round(
        &db,
        &mut m,
        1,
        |i| i % 4 == 1,
        |i| i % 11 == 3,
        (2_000, 2_100),
        false,
    );
    db.flush().expect("fixture: flush");
    db.compact().expect("fixture: compact");
    write_round(
        &db,
        &mut m,
        2,
        |i| i % 2 == 0,
        |i| i % 13 == 5,
        (3_000, 3_050),
        false,
    );
    db.flush().expect("fixture: flush");
    write_round(
        &db,
        &mut m,
        3,
        |i| i % 50 == 0,
        |i| i % 97 == 1,
        (4_000, 4_010),
        true,
    );
    db.sync_wal().expect("fixture: sync_wal");
    db.close().expect("fixture: close");
    m
}

pub struct Fixture {
    pub fs: SimFs,
    pub model: Model,
}

/// The fixture, built once per test binary (closed: every byte synced).
pub fn fixture() -> &'static Fixture {
    static F: OnceLock<Fixture> = OnceLock::new();
    F.get_or_init(|| {
        let fs = SimFs::new();
        let model = build_store(arc(&fs), dir());
        check_fixture(&fs);
        Fixture { fs, model }
    })
}

/// A private copy of the fixture.
pub fn fresh() -> SimFs {
    fixture().fs.fork()
}

pub fn model() -> &'static Model {
    &fixture().model
}

/// The levels holding tables, ascending.
pub fn levels(ts: &[TableInfo]) -> Vec<usize> {
    ts.iter()
        .map(|t| t.level)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// The fixture's middle level (L1) and deepest level (L2).
pub fn mid_and_deep(ts: &[TableInfo]) -> (usize, usize) {
    let ls = levels(ts);
    assert!(
        ls.len() == 3 && ls[0] == 0,
        "test bug: the fixture's levels are {ls:?}, want L0 and two deeper"
    );
    (ls[1], ls[2])
}

/// Checks the fixture has every part the tests need; panics naming what
/// is missing.
pub fn check_fixture(fs: &SimFs) {
    let ts = sim_tables(fs);
    let (mid, deep) = mid_and_deep(&ts);
    let has = |what: &str, ok: bool| assert!(ok, "fixture: no {what}; {}", shape(&ts));
    has(
        "L0 table with range deletes",
        ts.iter().any(|t| t.level == 0 && t.footer.rd.is_some()),
    );
    has(
        "mid-level table with range deletes",
        ts.iter().any(|t| t.level == mid && t.footer.rd.is_some()),
    );
    has(
        "mid-level table with run pages",
        ts.iter().any(|t| t.level == mid && t.has_runs()),
    );
    has(
        "table with a large region",
        ts.iter().any(|t| t.footer.large_pages > 0),
    );
    has(
        "table with an index of two levels",
        ts.iter().any(|t| t.footer.index_levels >= 2),
    );
    has(
        "deepest table without range deletes",
        ts.iter().any(|t| t.level == deep && t.footer.rd.is_none()),
    );
    has(
        "table without range deletes, with runs, above or at the deepest level",
        ts.iter()
            .any(|t| t.level > 0 && t.footer.rd.is_none() && t.has_runs()),
    );
    let (records, _) = live_wal(fs);
    assert!(
        records >= 3,
        "fixture: the live WAL holds {records} records"
    );
}

pub fn shape(ts: &[TableInfo]) -> String {
    ts.iter()
        .map(|t| {
            format!(
                "L{} {} ({} pages, {} entries, runs {}, large {}, rd {:?}, index levels {})",
                t.level,
                t.name,
                t.pages(),
                t.footer.entries,
                t.has_runs(),
                t.footer.large_pages,
                t.footer.rd.map(|r| r.fragments),
                t.footer.index_levels
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

// ───────────────────────────── the store's state ─────────────────────────────

/// The live WAL chain (from the manifest's `log_number`): its record count
/// and its largest seq. Read from the bytes, under the store key each
/// segment's header holds (slice FMT-W): `wal::recover` knows no store.
pub fn live_wal(fs: &SimFs) -> (u64, u64) {
    let (mut records, mut max_seq) = (0, 0);
    for (name, b) in crate::verify_util::live_segments(&arc(fs), dir()) {
        let recs = crate::audit_util::wal_verified(&dir().join("wal").join(name), &b);
        let first_seq = u64::from_le_bytes(b[0x28..0x30].try_into().unwrap());
        records += recs.len() as u64;
        max_seq = recs.last().map_or(first_seq - 1, |r| r.1);
    }
    (records, max_seq)
}

/// The highest seq the closed store holds anywhere: the manifest's
/// `last_seq` or the WAL's.
pub fn expected_last_seq(fs: &SimFs) -> u64 {
    let st = state(&arc(fs), dir());
    st.last_seq.max(live_wal(fs).1)
}

pub fn store_uuid(fs: &SimFs) -> [u8; 16] {
    state(&arc(fs), dir()).identity.store_uuid
}

/// Every file under `<dir>/lost/` with its bytes.
pub fn lost_files(fs: &dyn Fs) -> BTreeMap<String, Vec<u8>> {
    let lost = dir().join("lost");
    fs.list(&lost)
        .unwrap_or_default()
        .into_iter()
        .filter_map(|n| fs.read_all(&lost.join(&n)).ok().map(|b| (n, b)))
        .collect()
}

/// The `table_content` (bytes without what binds them to one object) of
/// every table file in the store directory and every file in `lost/`.
pub fn table_contents_present(fs: &dyn Fs) -> BTreeSet<Vec<u8>> {
    let mut out = BTreeSet::new();
    for n in fs.list(dir()).unwrap_or_default() {
        if n.ends_with(".gtb")
            && let Ok(b) = fs.read_all(&dir().join(&n))
        {
            out.insert(crate::audit_util::table_content(&b));
        }
    }
    for b in lost_files(fs).into_values() {
        out.insert(crate::audit_util::table_content(&b));
    }
    out
}

/// Every table file `originals` held is still in the directory or in
/// `lost/` (compared without object binding: open may dedupe a copy).
#[track_caller]
pub fn assert_originals_kept(fs: &dyn Fs, originals: &BTreeMap<u64, Vec<u8>>, ctx: &str) {
    let present = table_contents_present(fs);
    for (n, b) in originals {
        assert!(
            present.contains(&crate::audit_util::table_content(b)),
            "{ctx}: original table {} is gone: in neither the directory nor lost/ (dir {:?}, \
             lost {:?})",
            table_name(*n),
            fs.list(dir()).unwrap_or_default(),
            lost_files(fs).keys().collect::<Vec<_>>()
        );
    }
}

/// The table files of the store, by number, with their bytes.
pub fn table_bytes(ts: &[TableInfo]) -> BTreeMap<u64, Vec<u8>> {
    ts.iter()
        .map(|t| (t.meta.number, t.bytes.clone()))
        .collect()
}

// ───────────────────────────── repair and checks ─────────────────────────────

#[track_caller]
pub fn run_repair(fs: &SimFs, ro: &RepairOptions, ctx: &str) -> RepairReport {
    repair(arc(fs), dir(), ro).unwrap_or_else(|e| panic!("{ctx}: repair returned Err: {e:?}"))
}

/// Flips bit 4 of the byte at `at` of `path`, durably (a closed store).
/// Returns the file's new bytes.
pub fn flip(fs: &dyn Fs, path: &Path, at: u64) -> Vec<u8> {
    let mut b = fs
        .read_all(path)
        .unwrap_or_else(|e| panic!("test: read {}: {e}", path.display()));
    let at = usize::try_from(at).expect("test: offset");
    assert!(at < b.len(), "test bug: flip at {at} of {} B", b.len());
    b[at] ^= 0x10;
    rewrite(fs, path, &b);
    b
}

#[track_caller]
pub fn reopen(fs: &SimFs, ctx: &str) -> Db {
    Db::open(arc(fs), dir(), opts()).unwrap_or_else(|e| panic!("{ctx}: open after repair: {e}"))
}

/// The expected read of key `i` after an entry of it whose value was lost
/// (and became a tombstone at its seq): `None` if that entry held the
/// newest visible value (`clean`), else the model's (a newer version, or a
/// deletion, wins).
pub fn after_value_loss(model: &Model, i: u64, clean: &[u8]) -> Option<Vec<u8>> {
    match model.get(&i).cloned().flatten() {
        Some(v) if v == clean => None,
        other => other,
    }
}

/// Every key `i` in `0..N` reads `want(i)`, except keys `skip` accepts,
/// which must read without error.
#[track_caller]
pub fn check_reads(
    db: &Db,
    want: &dyn Fn(u64) -> Option<Vec<u8>>,
    skip: &dyn Fn(u64) -> bool,
    ctx: &str,
) {
    let mut wrong = Vec::new();
    for i in 0..N {
        let got = db.get(&key(i));
        if skip(i) {
            if let Err(e) = got {
                panic!("{ctx}: get of key {i} (in the damaged part) returned Err: {e}");
            }
            continue;
        }
        let got = got.unwrap_or_else(|e| panic!("{ctx}: get of key {i}: {e}"));
        if got != want(i) {
            wrong.push((
                i,
                got.as_ref().map(Vec::len),
                want(i).as_ref().map(Vec::len),
            ));
        }
    }
    assert!(
        wrong.is_empty(),
        "{ctx}: {} keys outside the damaged part read wrong (index, got len, want len), \
         first: {:?}",
        wrong.len(),
        &wrong[..wrong.len().min(10)]
    );
}

#[track_caller]
pub fn table_report<'a>(r: &'a RepairReport, number: u64, ctx: &str) -> &'a TableRepair {
    let found: Vec<&TableRepair> = r.tables.iter().filter(|t| t.number == number).collect();
    assert_eq!(
        found.len(),
        1,
        "{ctx}: the report lists table {} {} times: {:?}",
        table_name(number),
        found.len(),
        r.tables.iter().map(|t| t.number).collect::<Vec<_>>()
    );
    found[0]
}

/// The report names exactly the tables of `ts` as inputs, ascending, with
/// their levels (`with_levels`: the manifest path) or none.
#[track_caller]
pub fn assert_inputs(r: &RepairReport, ts: &[TableInfo], with_levels: bool, ctx: &str) {
    let want: Vec<u64> = ts
        .iter()
        .map(|t| t.meta.number)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let got: Vec<u64> = r.tables.iter().map(|t| t.number).collect();
    assert_eq!(got, want, "{ctx}: the report's input tables (ascending)");
    for t in ts {
        let tr = table_report(r, t.meta.number, ctx);
        let want = with_levels.then_some(t.level);
        assert_eq!(tr.level, want, "{ctx}: the level of {}", t.name);
    }
}

/// `tr` reports `t` salvaged whole: every entry, nothing lost.
#[track_caller]
pub fn assert_whole(tr: &TableRepair, t: &TableInfo, ctx: &str) {
    assert_eq!(
        tr.entries_recovered, t.footer.entries,
        "{ctx}: entries recovered from the undamaged {}",
        t.name
    );
    assert_eq!(tr.values_lost, 0, "{ctx}: values lost in {}", t.name);
    assert!(
        tr.lost_ranges.is_empty(),
        "{ctx}: key ranges lost in {}: {:?}",
        t.name,
        tr.lost_ranges
    );
    assert!(
        !tr.range_dels_lost,
        "{ctx}: range tombstones lost in {}",
        t.name
    );
}

/// Every input of a real run was moved to `lost/`: `lost_name` is set,
/// `lost/<name>` holds the original's bytes, and the directory no longer
/// holds the original.
#[track_caller]
pub fn assert_moved_to_lost(
    fs: &SimFs,
    r: &RepairReport,
    originals: &BTreeMap<u64, Vec<u8>>,
    ctx: &str,
) {
    let lost = lost_files(fs);
    for tr in &r.tables {
        let name = tr.lost_name.as_ref().unwrap_or_else(|| {
            panic!(
                "{ctx}: input {} has no lost_name: it must be moved to lost/",
                table_name(tr.number)
            )
        });
        let want = originals
            .get(&tr.number)
            .unwrap_or_else(|| panic!("{ctx}: test bug: no original for {}", tr.number));
        let got = lost.get(name).unwrap_or_else(|| {
            panic!(
                "{ctx}: lost/{name} (input {}) does not exist; lost/ holds {:?}",
                table_name(tr.number),
                lost.keys().collect::<Vec<_>>()
            )
        });
        assert!(
            got == want,
            "{ctx}: lost/{name} is not the original {} byte for byte",
            table_name(tr.number)
        );
        assert!(
            !fs.exists(&dir().join(table_name(tr.number))),
            "{ctx}: the input {} is still in the store directory",
            table_name(tr.number)
        );
    }
}

/// The repaired store's manifest (read before any open): every table of
/// `r.output_tables` in one level at least 1, every other level empty,
/// numbers above every input's, `last_seq` = `r.last_seq`, the original
/// store UUID, and its WAL floor segment present.
#[track_caller]
pub fn assert_layout(fs: &SimFs, r: &RepairReport, uuid: [u8; 16], inputs_max: u64, ctx: &str) {
    let st = state(&arc(fs), dir());
    let non_empty: Vec<usize> = st
        .levels
        .iter()
        .enumerate()
        .filter(|(_, l)| !l.is_empty())
        .map(|(i, _)| i)
        .collect();
    assert!(
        !r.output_tables.is_empty(),
        "{ctx}: the report lists no output table"
    );
    assert_eq!(
        non_empty.len(),
        1,
        "{ctx}: the repaired version has tables in levels {non_empty:?}, want one level"
    );
    assert!(
        non_empty[0] >= 1,
        "{ctx}: the repaired tables are in L0, want one level at least 1"
    );
    let mut numbers: Vec<u64> = st.levels[non_empty[0]].iter().map(|m| m.number).collect();
    numbers.sort_unstable();
    assert_eq!(
        numbers, r.output_tables,
        "{ctx}: the manifest's tables and the report's output_tables"
    );
    assert!(
        numbers.iter().all(|&n| n > inputs_max),
        "{ctx}: an output number is not above every input ({inputs_max}): {numbers:?}"
    );
    assert!(
        st.next_file > numbers.last().copied().unwrap_or(0) && st.next_file > st.log_number,
        "{ctx}: next_file {} not above every number used",
        st.next_file
    );
    assert_eq!(st.last_seq, r.last_seq, "{ctx}: the manifest's last_seq");
    assert_eq!(
        st.identity.store_uuid, uuid,
        "{ctx}: the repaired store's UUID is not the original's"
    );
    let floor = dir()
        .join("wal")
        .join(format!("{:016x}.log", st.log_number));
    assert!(
        fs.exists(&floor),
        "{ctx}: the WAL floor segment {} is missing",
        floor.display()
    );
    for n in &numbers {
        assert!(
            fs.exists(&dir().join(table_name(*n))),
            "{ctx}: output table {} is missing",
            table_name(*n)
        );
    }
}

/// `verify()` is clean and `compact_all` succeeds.
#[track_caller]
pub fn assert_verify_and_compact(db: &Db, ctx: &str) {
    let v = db
        .verify()
        .unwrap_or_else(|e| panic!("{ctx}: verify returned Err: {e}"));
    assert!(
        v.is_clean(),
        "{ctx}: the repaired store does not verify: {}",
        crate::verify_util::show(&v)
    );
    db.compact_all()
        .unwrap_or_else(|e| panic!("{ctx}: compact_all on the repaired store: {e}"));
}

pub fn in_any(ranges: &[KeyRange], k: &[u8]) -> bool {
    ranges.iter().any(|r| inclusive(r, k))
}

/// The tests' own reading of a [`KeyRange`]: both bounds inclusive.
pub fn inclusive(r: &KeyRange, k: &[u8]) -> bool {
    r.lower.as_deref().is_none_or(|l| l <= k) && r.upper.as_deref().is_none_or(|u| k <= u)
}

// ───────────────────────────── reading a table's bytes ─────────────────────────────

pub fn context(t: &TableInfo) -> TableContext {
    let f = &t.footer;
    TableContext {
        object_id: t.meta.number,
        seed: t.identity().seed(),
        cutoffs: Cutoffs::new(usize::from(f.inline_max), usize::from(f.old_inline_max))
            .unwrap_or_else(|e| panic!("test bug: cutoffs of {}: {e}", t.name)),
        group_pages: f.group_pages,
        large_pages: f.large_pages,
        // Slice CC (minor 7): under `GLUON_CRASH_ILV` the fixture's tables
        // are ILV tables (P2: `ilv_map_pages` ≥ 1 exactly with
        // `ILV_TABLE`).
        ilv: f.ilv_map_pages > 0,
        codec: gluon_storage::page::CodecContext::NONE,
    }
}

/// Key page `p` of `t`, parsed from the clean bytes `t` captured.
#[track_caller]
pub fn parse_page(t: &TableInfo, p: u32) -> KeyPage {
    parse_key_page(&t.page(p), p, &context(t))
        .unwrap_or_else(|e| panic!("test bug: key page {p} of {}: {e}", t.name))
}

/// The distinct user keys of a key page, in order.
pub fn distinct_keys(kp: &KeyPage) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = Vec::new();
    for e in kp.entries() {
        if out.last() != Some(&e.key) {
            out.push(e.key.clone());
        }
    }
    out
}

/// The entries of key page `p` of `t` whose run value touches run page
/// `j` of its group: (key, clean value).
pub fn run_entries_on(t: &TableInfo, p: u32, j: u32) -> Vec<(Vec<u8>, Vec<u8>)> {
    let kp = parse_page(t, p);
    let run_at = (p as usize + 1) * PAGE_SIZE;
    let mut out = Vec::new();
    for e in kp.entries() {
        if let ValueLoc::Run { start, end } = e.value {
            let (a, b) = (start as usize, end as usize);
            let pages = a / PAGE_SIZE..b.div_ceil(PAGE_SIZE);
            if pages.contains(&(j as usize)) {
                out.push((e.key.clone(), t.bytes[run_at + a..run_at + b].to_vec()));
            }
        }
    }
    out
}

/// One large extent of a table: its absolute pages, its key and its
/// clean value.
#[derive(Debug, Clone)]
pub struct Extent {
    pub pages: Range<u32>,
    pub key: Vec<u8>,
    pub value: Vec<u8>,
}

fn extent_pages(r: &LargeRef) -> u32 {
    let segments = u64::from(r.len).div_ceil(65_536);
    let dir_pages = segments.div_ceil(509);
    (dir_pages + u64::from(r.len).div_ceil(PAGE_SIZE as u64)) as u32
}

/// Every large extent of `t`, in key order.
pub fn extents(t: &TableInfo) -> Vec<Extent> {
    let f = &t.footer;
    assert_eq!(
        f.large_first, f.group_pages,
        "test bug: the large region of {} does not follow the group region",
        t.name
    );
    let region: Vec<PageBuf> = (f.large_first..f.large_first + f.large_pages)
        .map(|q| t.page(q))
        .collect();
    let ctx = context(t);
    let mut out = Vec::new();
    for (p, _) in t.key_pages() {
        for e in parse_page(t, p).entries() {
            if let ValueLoc::Large(r) = e.value {
                let value = read_large(&r, &region, &ctx)
                    .unwrap_or_else(|e| panic!("test bug: a large value of {}: {e}", t.name));
                let first = f.large_first + r.first_page;
                out.push(Extent {
                    pages: first..first + extent_pages(&r),
                    key: e.key.clone(),
                    value,
                });
            }
        }
    }
    out
}

/// A range tombstone: `[start, end)` (`None`: unbounded), seq.
pub type Frag = (Vec<u8>, Option<Vec<u8>>, u64);

/// The range tombstones of `t`'s section, decoded from its clean pages
/// (the POC's reading of the section stream: per record, LEB128 start
/// length, end length and seq count, the two keys, the seqs as u64 LE).
pub fn fragments(t: &TableInfo) -> Vec<Frag> {
    let mut stream = Vec::new();
    for q in t.rd_pages() {
        let b = t.page(q);
        let used = (u32::from_le_bytes(b[0..4].try_into().unwrap()) as usize).min(0xFE8 - 8);
        stream.extend_from_slice(&b[8..8 + used]);
    }
    fn varint(b: &[u8], at: &mut usize) -> Option<u64> {
        let mut v = 0u64;
        for i in 0..10 {
            let x = *b.get(*at)?;
            *at += 1;
            v |= u64::from(x & 0x7F) << (7 * i);
            if x & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }
    let mut out = Vec::new();
    let mut at = 0usize;
    let b = &stream[..];
    let one = |at: &mut usize| -> Option<Vec<Frag>> {
        let sl = varint(b, at)? as usize;
        let el = varint(b, at)? as usize;
        let n = varint(b, at)? as usize;
        let start = b.get(*at..*at + sl)?.to_vec();
        *at += sl;
        let end = b.get(*at..*at + el)?.to_vec();
        *at += el;
        let mut v = Vec::new();
        for _ in 0..n {
            let q = u64::from_le_bytes(b.get(*at..*at + 8)?.try_into().ok()?);
            *at += 8;
            v.push((start.clone(), (el > 0).then(|| end.clone()), q));
        }
        Some(v)
    };
    while at < b.len() {
        match one(&mut at) {
            Some(v) => out.extend(v),
            None => break,
        }
    }
    let want = t.footer.rd.map_or(0, |r| r.seqs as usize);
    assert_eq!(
        out.len(),
        want,
        "test bug: decoded {} range tombstones of {}, the footer says {want}",
        out.len(),
        t.name
    );
    out
}

/// The span `[min start, max end)` of `t`'s range tombstones.
pub fn rd_span(t: &TableInfo) -> (Vec<u8>, Option<Vec<u8>>) {
    let fs = fragments(t);
    let start = fs
        .iter()
        .map(|f| f.0.clone())
        .min()
        .unwrap_or_else(|| panic!("test bug: {} has no range tombstone", t.name));
    let end = if fs.iter().any(|f| f.1.is_none()) {
        None
    } else {
        fs.iter().filter_map(|f| f.1.clone()).max()
    };
    (start, end)
}

/// The key indices in `[start, end)`.
pub fn indices_in(start: &[u8], end: Option<&[u8]>) -> BTreeSet<u64> {
    (0..N)
        .filter(|&i| {
            let k = key(i);
            k.as_slice() >= start && end.is_none_or(|e| k.as_slice() < e)
        })
        .collect()
}

/// The path of a file in the store directory.
pub fn in_dir(name: &str) -> PathBuf {
    dir().join(name)
}
