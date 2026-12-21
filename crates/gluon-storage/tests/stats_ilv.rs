//! Slice OPT1 (design 06 revision 7, §I.6 "`Db::stats`", §I.8 OPT1):
//! the stats counters match a hand-counted small store.
//!
//! # The interface under test (this red commit)
//!
//! ```text
//! gluon_storage::Db::stats() -> db::DbStats
//! gluon_storage::db::DbStats { levels: Vec<LevelStats>, reads: ReadStats }
//! gluon_storage::db::LevelStats { ilv_tables, runs_tables, key_pages, value_pages,
//!     map_pages, map_bytes, packed_raw_bytes, .. }
//! gluon_storage::db::ReadStats { cold_gets_key_page, cold_gets_map, cold_gets_fallback,
//!     get_pages_read, tag_collision_pages, carried_reads_apart, memo_reuses,
//!     fill_ck_loads, fill_ck_empty, holes_filled }
//! gluon_storage::verify::TableReport { .., packed_values, inline_values,
//!     out_of_line_values, raw_fallback_values, packed_stored_bytes }
//! ```
//!
//! Ruling 1 (maintainer, OPT1 review): `Db::stats` does no I/O. It
//! reports what the loaded footers, the manifest and the in-memory
//! counters know; every call here is checked to read no table file (a
//! [`LogFs`], every table loaded first). The counts that need a key-page
//! walk (entries by kind, raw fallbacks, packed stored bytes) are the
//! verify report's, per table, a raw fallback counted against the open
//! options' `compression.min_value_bytes`.
//!
//! The names are the test-author's reading of §I.6's list (the slice file
//! names none; see the report's ambiguities).
//!
//! # Per level (what the tables hold)
//!
//! A two-level store: L1, one ILV table (`max_back` 4, `C` 1,024) written
//! by a packed compaction (`Simdlz`, `min_value_bytes` 512) of
//! compressible text, incompressible candidates (they fall back raw), small
//! inline values and one large value; L0, one runs table written with
//! codec `None` of small inline values (none above 512 B, so no reading of
//! "raw fallback" counts one) and tombstones. The expected counts are
//! taken from the table files themselves (footers, and each entry's kind
//! and stored bytes through `Table2::iter`). Per level, `Db::stats`'
//! footer-known counts must equal them while the store is open and after
//! a reopen under other options (the counts describe the tables); per
//! table, `Db::verify`'s `TableReport` must hold the walked counts, its
//! raw fallbacks under each open's `min_value_bytes` (512, 1,200, 4,096).
//!
//! # Per store (the read counters)
//!
//! On `tests/ilv_path_util`'s fixtures, whose reads IL5-IL7 pinned:
//!
//! - every key of `fx_get` read cold: each counted by its kind (key page
//!   alone, one read by the map, fallback) as `Fx::plan` and the map
//!   record give it, and `get_pages_read` the group-region pages the log
//!   saw; `tag_collision_pages` is 0 until the colliding key is read, then
//!   at most the pages of its read;
//! - `fx_get` held as a shell: every cold get is a fallback; `fx_unlisted`'s
//!   key 6 (record `0xFF`): a fallback;
//! - `fx_holes`: a `fill_ck` load that reads nothing (e09's pages cached,
//!   scan from e06), one that reads (e01's pages cached, scan from e02),
//!   and `Db::scan(e02, None, 2)` filling holes 4 and 5;
//! - `fx_uniform(600)` as a shell, uncached: `carried_reads_apart` is the
//!   one-page reads of the group region (and the IL6 hook's count);
//! - `fx_uniform(30)`, uncached, a full forward scan: `memo_reuses` is the
//!   covered pages of every key page less the value pages hashed
//!   (`table2::ilv_value_hashes`): each covered page of each key page is
//!   either hashed or lent under the memo.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test stats_ilv`.

mod audit_util;
mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_path_util;
mod ilv_read_util;
mod ilv_util;
mod verify_util;

use std::sync::Arc;

use gluon_storage::compress::{Codec, parse_raw_len};
use gluon_storage::db::{Background, DbStats, LevelStats, ReadStats, ValueLayout};
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::page::{PAGE_SIZE, ValueKind};
use gluon_storage::table2::Table2;
use gluon_storage::verify::TableReport;
use gluon_storage::{Db, Options, WriteBatch};

use ilv_path_util::*;
use verify_util::TableInfo;

// ───────────────────────────── per level ─────────────────────────────

const MIN: usize = 512;

fn lvl_text(r: &mut SimRng, n: usize) -> Vec<u8> {
    const W: [&str; 8] = [
        "gluon", "level", "stats", "packed", "page", "value", "table", "store",
    ];
    let mut v = Vec::with_capacity(n + 64);
    while v.len() < n {
        let rec = format!(
            "{{\"n\":{},\"w\":\"{}\",\"x\":\"{}\"}},",
            r.below(1 << 16),
            W[r.below(8) as usize],
            W[r.below(8) as usize]
        );
        v.extend_from_slice(rec.as_bytes());
    }
    v.truncate(n);
    v
}

fn lvl_noise(r: &mut SimRng, n: usize) -> Vec<u8> {
    (0..n).map(|_| r.next_u64() as u8).collect()
}

fn lvl_opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 8 << 20;
    o.table_bytes = 64 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 128;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o
}

/// The packed L1 writer: ILV `max_back` 4, `C` 1,024, simdlz.
fn l1_opts() -> Options {
    let mut o = lvl_opts();
    o.value_layout = ValueLayout::Interleaved { max_back: 4 };
    o.inline_value_max = 1_024;
    o.compression.codec = Codec::Simdlz;
    o.compression.min_value_bytes = MIN as u32;
    o
}

/// The codec-0 L0 writer: runs, `C` 512.
fn l0_opts() -> Options {
    let mut o = lvl_opts();
    o.value_layout = ValueLayout::Runs;
    o.compression.codec = Codec::None;
    o
}

/// Builds the two-level store (module docs) and returns it closed.
fn two_level_store() -> SimFs {
    let fs = SimFs::new();
    let db =
        Db::open(verify_util::arc(&fs), verify_util::dir(), l1_opts()).expect("open L1 writer");
    let mut r = SimRng::new(0x0F71_57A7);
    let mut b = WriteBatch::new();
    for i in 0..160u64 {
        let v = match i % 4 {
            // Candidates that do not pack: raw fallback (inline at
            // 513..=1,024, run above).
            0 => {
                let n = 600 + r.below(1_400) as usize;
                lvl_noise(&mut r, n)
            }
            1 => {
                let n = 1_500 + r.below(1_500) as usize;
                lvl_text(&mut r, n)
            }
            2 => {
                let n = 20 + r.below(200) as usize;
                lvl_text(&mut r, n)
            }
            _ => {
                let n = 5_000 + r.below(4_000) as usize;
                lvl_text(&mut r, n)
            }
        };
        b.put(format!("st/a{i:05}").as_bytes(), &v);
    }
    b.put(b"st/a99999", &lvl_noise(&mut r, 70_000));
    db.write(&b, true).expect("write L1 data");
    db.flush().expect("flush");
    db.compact_all().expect("compact_all");
    db.close().expect("close");

    let db =
        Db::open(verify_util::arc(&fs), verify_util::dir(), l0_opts()).expect("open L0 writer");
    let mut b = WriteBatch::new();
    for i in 0..60u64 {
        let n = 10 + r.below(400) as usize;
        b.put(format!("st/b{i:05}").as_bytes(), &lvl_text(&mut r, n));
    }
    for i in [3u64, 17, 42] {
        b.delete(format!("st/a{i:05}").as_bytes());
    }
    db.write(&b, true).expect("write L0 data");
    db.flush().expect("flush");
    db.close().expect("close");
    fs
}

fn footer_is_ilv(t: &TableInfo) -> bool {
    let f = &t.bytes[t.bytes.len() - PAGE_SIZE..];
    u32::from_le_bytes(f[0x0C..0x10].try_into().unwrap()) & 2 != 0
}

/// The part of [`LevelStats`] that `Db::stats` reports: what the loaded
/// footers know (ruling 1: `Db::stats` does no I/O).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Footed {
    ilv_tables: u64,
    runs_tables: u64,
    key_pages: u64,
    value_pages: u64,
    map_pages: u64,
    map_bytes: u64,
    packed_raw_bytes: u64,
}

impl Footed {
    fn of(s: &LevelStats) -> Footed {
        Footed {
            ilv_tables: s.ilv_tables,
            runs_tables: s.runs_tables,
            key_pages: s.key_pages,
            value_pages: s.value_pages,
            map_pages: s.map_pages,
            map_bytes: s.map_bytes,
            packed_raw_bytes: s.packed_raw_bytes,
        }
    }

    fn add(&mut self, b: &Footed) {
        self.ilv_tables += b.ilv_tables;
        self.runs_tables += b.runs_tables;
        self.key_pages += b.key_pages;
        self.value_pages += b.value_pages;
        self.map_pages += b.map_pages;
        self.map_bytes += b.map_bytes;
        self.packed_raw_bytes += b.packed_raw_bytes;
    }
}

/// The counts of one table that need its key pages walked: the verify
/// report's (ruling 1), [`TableReport`]'s fields of the same names.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Kinds {
    inline_values: u64,
    out_of_line_values: u64,
    packed_values: u64,
    raw_fallback_values: u64,
    packed_stored_bytes: u64,
}

impl Kinds {
    fn of(r: &TableReport) -> Kinds {
        Kinds {
            inline_values: r.inline_values,
            out_of_line_values: r.out_of_line_values,
            packed_values: r.packed_values,
            raw_fallback_values: r.raw_fallback_values,
            packed_stored_bytes: r.packed_stored_bytes,
        }
    }
}

/// The hand count of one table, from its file: its footer's counts, and
/// its entries' kinds and stored lengths through `Table2::iter`, a raw
/// fallback being a raw value of a codec-1 table above `min` and at most
/// 65,536 B.
fn count_table(fs: &Arc<dyn Fs>, t: &TableInfo, min: usize) -> (Footed, Kinds) {
    let mut s = Footed::default();
    if footer_is_ilv(t) {
        s.ilv_tables = 1;
    } else {
        s.runs_tables = 1;
    }
    let f = &t.footer;
    s.key_pages = u64::from(f.key_pages);
    s.value_pages = u64::from(f.group_pages - f.key_pages);
    s.map_pages = u64::from(f.ilv_map_pages);
    s.map_bytes = s.map_pages * PAGE_SIZE as u64;
    let codec = f.codec.codec_mask != 0;
    let mut k = Kinds::default();
    let table = Table2::open(fs, &t.path, t.pages(), t.identity())
        .unwrap_or_else(|e| panic!("open table {}: {e}", t.name));
    let mut it = table.iter();
    while let Some(e) = it
        .next()
        .unwrap_or_else(|e| panic!("read table {}: {e}", t.name))
    {
        let candidate = codec && e.value.len() > min && e.value.len() <= 65_536;
        match e.kind {
            ValueKind::Tombstone => {}
            ValueKind::Inline => {
                k.inline_values += 1;
                k.raw_fallback_values += u64::from(candidate);
            }
            ValueKind::Run => {
                k.out_of_line_values += 1;
                k.raw_fallback_values += u64::from(candidate);
            }
            ValueKind::Large => k.out_of_line_values += 1,
            ValueKind::PackedValue | ValueKind::PackedRun => {
                if e.kind == ValueKind::PackedValue {
                    k.inline_values += 1;
                } else {
                    k.out_of_line_values += 1;
                }
                k.packed_values += 1;
                k.packed_stored_bytes += e.value.len() as u64;
                let (raw, _) = parse_raw_len(e.value).expect("a packed value's varint");
                s.packed_raw_bytes += raw as u64;
            }
        }
    }
    (s, k)
}

/// The hand count of the footer-known counts per level (index = level).
fn hand_count(fs: &SimFs) -> Vec<Footed> {
    let dynfs = verify_util::arc(fs);
    let mut out: Vec<Footed> = Vec::new();
    for t in verify_util::sim_tables(fs) {
        if out.len() <= t.level {
            out.resize(t.level + 1, Footed::default());
        }
        let (c, _) = count_table(&dynfs, &t, MIN);
        out[t.level].add(&c);
    }
    out
}

/// `Db::stats` with every table loaded and the read log empty: it must
/// read no table file (ruling 1: it reports what the loaded footers, the
/// manifest and the in-memory counters know).
#[track_caller]
fn stats_io_free(db: &Db, log: &LogFs, what: &str) -> DbStats {
    log.clear();
    let s = db.stats();
    let io = log.take();
    assert!(
        io.is_empty(),
        "{what}: Db::stats read {} B in {} reads of table files (it must do no I/O): {:?}",
        io.iter().map(|r| r.len).sum::<u64>(),
        io.len(),
        &io[..io.len().min(8)]
    );
    s
}

#[track_caller]
fn same_levels(got: &DbStats, want: &[Footed], what: &str) {
    let n = got.levels.len().max(want.len());
    for l in 0..n {
        let g = got.levels.get(l).map(Footed::of).unwrap_or_default();
        let w = want.get(l).copied().unwrap_or_default();
        assert_eq!(
            g, w,
            "{what}: L{l}'s footer-known stats (left: Db::stats, right: the hand count)"
        );
    }
}

/// The store `fs` opened under `o` over a [`LogFs`], every table loaded
/// (so its footer is in memory), the log empty.
fn open_logged(fs: &SimFs, o: Options, what: &str) -> (Db, LogFs) {
    let log = LogFs::over(verify_util::arc(fs));
    let db =
        Db::open(log.arc(), verify_util::dir(), o).unwrap_or_else(|e| panic!("{what}: open: {e}"));
    db.check_table_cache()
        .unwrap_or_else(|e| panic!("{what}: load the tables: {e}"));
    log.clear();
    (db, log)
}

/// §I.6: "`Db::stats` reports, per level: ILV and runs tables, key pages,
/// value pages, map pages and bytes, [..] stored and raw value bytes", as
/// far as the loaded footers know them (ruling 1: no I/O). The entry-kind
/// and raw-fallback counts and the packed stored bytes need the key pages
/// walked: [`table_kind_counts_are_in_the_verify_report`].
#[test]
fn level_stats_match_the_tables_hand_counted() {
    let fs = two_level_store();
    let want = hand_count(&fs);
    // The fixture holds what the counts are about.
    assert!(want.len() == 2, "fixture: L0 and L1: {want:?}");
    let (l0, l1) = (want[0], want[1]);
    assert_eq!(
        (l0.runs_tables, l0.ilv_tables, l1.ilv_tables, l1.runs_tables),
        (1, 0, 1, 0),
        "fixture: a runs L0 table over an ILV L1 table: {want:?}"
    );
    assert!(
        l1.map_pages > 0 && l1.value_pages > 0 && l1.packed_raw_bytes > 0,
        "fixture: the L1 table packs and has a map: {l1:?}"
    );
    assert!(
        l0.packed_raw_bytes == 0 && l0.map_pages == 0,
        "fixture: the L0 table is codec 0 with no map: {l0:?}"
    );
    // The footers' own `packed_raw_bytes` (F16) is the hand count's.
    let ts = verify_util::sim_tables(&fs);
    assert_eq!(
        ts.iter()
            .map(|t| (t.level, t.footer.codec.packed_raw_bytes))
            .collect::<Vec<_>>(),
        vec![(0, 0), (1, l1.packed_raw_bytes)],
        "fixture: the footers' packed_raw_bytes"
    );
    // While open (under the L0 writer's options), then after a reopen
    // under other options: the same counts, and no table file read.
    let (db, log) = open_logged(&fs, l0_opts(), "open under the L0 writer's options");
    let s = stats_io_free(&db, &log, "open under the L0 writer's options");
    same_levels(&s, &want, "open under the L0 writer's options");
    db.close().expect("close");
    let mut o = l1_opts();
    o.value_layout = ValueLayout::Interleaved { max_back: 16 };
    o.compression.min_value_bytes = 4_096;
    let (db, log) = open_logged(&fs, o, "reopened under ILV 16, min 4,096");
    let s = stats_io_free(&db, &log, "reopened under ILV 16, min 4,096");
    same_levels(&s, &want, "reopened under ILV 16, min 4,096");
    // A flush adds its table to L0's counts.
    db.put(b"st/c", b"one more").expect("put");
    db.flush().expect("flush");
    db.close().expect("close");
    let want2 = hand_count(&fs);
    assert_eq!(
        want2[0].ilv_tables + want2[0].runs_tables,
        2,
        "fixture: two L0 tables"
    );
    let (db, log) = open_logged(&fs, l0_opts(), "after one more flush");
    let s = stats_io_free(&db, &log, "after one more flush");
    same_levels(&s, &want2, "after one more flush");
    db.close().expect("close");
}

/// §I.6's "inline and out-of-line value counts, packed and raw-fallback
/// counts, stored [..] value bytes", per table, in the verify report
/// (ruling 1: they need the key-page walk `Db::verify` makes, so they are
/// `TableReport`'s, not `Db::stats`'). A raw fallback is counted against
/// the open options' `compression.min_value_bytes` (a table records no
/// candidate floor): the same tables give other raw-fallback counts under
/// another floor, and the same kind counts.
#[test]
fn table_kind_counts_are_in_the_verify_report() {
    let fs = two_level_store();
    let dynfs = verify_util::arc(&fs);
    let ts = verify_util::sim_tables(&fs);
    let mut fallbacks = Vec::new();
    for min in [MIN, 1_200, 4_096] {
        let mut o = l1_opts();
        o.compression.min_value_bytes = min as u32;
        let db = Db::open(verify_util::arc(&fs), verify_util::dir(), o)
            .unwrap_or_else(|e| panic!("min {min}: open: {e}"));
        let r = db
            .verify()
            .unwrap_or_else(|e| panic!("min {min}: verify: {e}"));
        assert!(r.is_clean(), "min {min}: a clean store: {r:?}");
        assert_eq!(
            r.table_reports.len(),
            ts.len(),
            "min {min}: one report per table: {:?}",
            r.table_reports
        );
        let mut l1_fallback = 0;
        for t in &ts {
            let (_, want) = count_table(&dynfs, t, min);
            let what = format!("min {min}, L{} table {}", t.level, t.name);
            if t.level == 0 {
                assert!(
                    want.inline_values > 0
                        && want.packed_values == 0
                        && want.raw_fallback_values == 0,
                    "fixture: {what}: codec 0, inline values: {want:?}"
                );
            } else {
                assert!(
                    want.inline_values > 0
                        && want.out_of_line_values > 0
                        && want.packed_values > 10
                        && want.packed_stored_bytes > 0,
                    "fixture: {what}: inline and out-of-line, packed values: {want:?}"
                );
                l1_fallback = want.raw_fallback_values;
            }
            let got = r
                .table_reports
                .iter()
                .find(|x| x.file.ends_with(&t.name))
                .unwrap_or_else(|| panic!("{what}: no table report: {:?}", r.table_reports));
            assert_eq!(
                Kinds::of(got),
                want,
                "{what}: the verify report's entry counts (left) against the hand count"
            );
        }
        fallbacks.push(l1_fallback);
        db.close().expect("close");
    }
    assert!(
        fallbacks[0] > 10
            && fallbacks[0] > fallbacks[1]
            && fallbacks[1] > 0
            && fallbacks[1] >= fallbacks[2],
        "fixture: the L1 table's raw fallbacks fall with the floor (512, 1,200, 4,096): \
         {fallbacks:?}"
    );
}

// ───────────────────────────── per store: cold gets ─────────────────────────────

/// The kind a cold get of `key` on `fx` is counted under: from the map
/// record (`0xFF`: fallback) and `Fx::plan` (one read: the map; else the
/// key page alone first).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GetKind {
    KeyPage,
    Map,
    Fallback,
}

fn kind_of(fx: &Fx, key: &[u8], pages: u8, shell: bool) -> GetKind {
    let (o, plan) = fx.plan(key, pages, shell);
    if shell || matches!(fx.recs[o], Rec::Unlisted) {
        return GetKind::Fallback;
    }
    match plan {
        Plan::Range(..) => GetKind::Map,
        Plan::KeyAlone => GetKind::KeyPage,
    }
}

fn reads_delta(a: &ReadStats, b: &ReadStats) -> ReadStats {
    let mut d = ReadStats::default();
    d.cold_gets_key_page = b.cold_gets_key_page - a.cold_gets_key_page;
    d.cold_gets_map = b.cold_gets_map - a.cold_gets_map;
    d.cold_gets_fallback = b.cold_gets_fallback - a.cold_gets_fallback;
    d.get_pages_read = b.get_pages_read - a.get_pages_read;
    d.tag_collision_pages = b.tag_collision_pages - a.tag_collision_pages;
    d.carried_reads_apart = b.carried_reads_apart - a.carried_reads_apart;
    d.memo_reuses = b.memo_reuses - a.memo_reuses;
    d.fill_ck_loads = b.fill_ck_loads - a.fill_ck_loads;
    d.fill_ck_empty = b.fill_ck_empty - a.fill_ck_empty;
    d.holes_filled = b.holes_filled - a.holes_filled;
    d
}

fn pages(r: &Reads) -> u64 {
    r.iter().map(|x| u64::from(x.1)).sum()
}

/// §I.6: "Per store: cold gets by kind (key page alone, one read by the
/// map, fallback), pages per get read, tag-collision pages". Every key of
/// `fx_get`, read cold, at `interleave_get_pages` 8 and 16. A key whose
/// own value is not out of line but whose record sends it to a range read
/// collided on its tag: its read's pages (all of them, or all but its key
/// page) are tag-collision pages.
#[test]
fn cold_get_counters_match_a_hand_count() {
    let fx = fx_get();
    let (_, a, b) = collision_group();
    assert!(
        fx.value_pages_of(&get_key(5, b)).is_empty()
            && fx.value_pages_of(&get_key(5, a)) == [17, 19],
        "fixture: the colliding key is inline; its tag's pair is another key's value"
    );
    for gp in [8u8, 16] {
        let (db, log) = fx.open(|o| o.interleave_get_pages = gp);
        let mut want = ReadStats::default();
        let (mut coll_lo, mut coll_hi) = (0u64, 0u64);
        let s0 = db.stats().reads;
        let keys: Vec<Vec<u8>> = fx.model.keys().cloned().collect();
        for k in &keys {
            let what = format!("interleave_get_pages {gp}, cold get {}", show(k));
            let reads = fx.cold_get(&db, &log, k, &what);
            let kind = kind_of(&fx, k, gp, false);
            match kind {
                GetKind::KeyPage => want.cold_gets_key_page += 1,
                GetKind::Map => want.cold_gets_map += 1,
                GetKind::Fallback => want.cold_gets_fallback += 1,
            }
            want.get_pages_read += pages(&reads);
            if kind == GetKind::Map && fx.value_pages_of(k).is_empty() {
                coll_lo += pages(&reads) - 1;
                coll_hi += pages(&reads);
            }
        }
        let d = reads_delta(&s0, &db.stats().reads);
        assert!(
            want.cold_gets_key_page > 0 && want.cold_gets_map > 0 && coll_lo > 0,
            "fixture: both kinds and a collision occur: {want:?}, collision pages \
             {coll_lo}..={coll_hi}"
        );
        assert_eq!(
            (
                d.cold_gets_key_page,
                d.cold_gets_map,
                d.cold_gets_fallback,
                d.get_pages_read
            ),
            (
                want.cold_gets_key_page,
                want.cold_gets_map,
                want.cold_gets_fallback,
                want.get_pages_read
            ),
            "gp {gp}: (key page alone, by the map, fallback, pages read) over {} cold gets: \
             Db::stats {d:?}",
            keys.len()
        );
        assert!(
            (coll_lo..=coll_hi).contains(&d.tag_collision_pages),
            "gp {gp}: tag-collision pages {} outside the hand count {coll_lo}..={coll_hi}: {d:?}",
            d.tag_collision_pages
        );
        // A cached get is not cold: nothing counted.
        let k = get_key(5, b);
        db.get(&k).expect("get");
        let s2 = db.stats().reads;
        db.get(&k).expect("cached get");
        let d = reads_delta(&s2, &db.stats().reads);
        assert_eq!(
            d,
            ReadStats::default(),
            "gp {gp}: a cached get counts nothing"
        );
        db.close().expect("close");
    }
}

/// The fallback: a shell table (no map) and a record `0xFF`.
#[test]
fn fallback_gets_are_counted_as_fallback() {
    let fx = fx_get();
    let (db, log) = fx.open_shell(|_| {});
    let s0 = db.stats().reads;
    let mut pages_read = 0;
    let n = fx.model.len() as u64;
    for k in fx.model.keys() {
        let reads = fx.cold_get(&db, &log, k, &format!("shell, {}", show(k)));
        pages_read += pages(&reads);
    }
    let d = reads_delta(&s0, &db.stats().reads);
    assert_eq!(
        (
            d.cold_gets_key_page,
            d.cold_gets_map,
            d.cold_gets_fallback,
            d.get_pages_read
        ),
        (0, 0, n, pages_read),
        "a shell: every cold get is a fallback: {d:?}"
    );
    db.close().expect("close");

    let fx = fx_unlisted();
    let keys = distinct_tag_keys();
    let (db, log) = fx.open(|_| {});
    let s0 = db.stats().reads;
    let reads = fx.cold_get(&db, &log, &keys[6], "record 0xFF, key 6");
    let d = reads_delta(&s0, &db.stats().reads);
    assert_eq!(
        (
            d.cold_gets_key_page,
            d.cold_gets_map,
            d.cold_gets_fallback,
            d.get_pages_read
        ),
        (0, 0, 1, pages(&reads)),
        "record 0xFF: a fallback: {d:?}"
    );
    db.close().expect("close");
}

// ───────────────────────────── per store: scans ─────────────────────────────

/// `fx_holes` (flushed, tombstones) with K1's key page cached by a cold
/// get of `prime`; then a forward scan from `seek`: the counters' change
/// over the scan.
fn primed(prime: usize, seek: usize, what: &str) -> ReadStats {
    let fx = fx_holes(true);
    let (db, log) = fx.open(|_| {});
    fx.cold_get(&db, &log, &gkey(1, prime), what);
    let s0 = stats_io_free(&db, &log, &format!("{what}: before the scan")).reads;
    let from = gkey(1, seek);
    let got = scan_fwd(&db, Some(&from)).unwrap_or_else(|e| panic!("{what}: scan: {e}"));
    assert!(
        got == model_from(&fx.model, Some(&from)),
        "{what}: the model"
    );
    let s1 = stats_io_free(&db, &log, &format!("{what}: after the scan")).reads;
    let d = reads_delta(&s0, &s1);
    db.close().expect("close");
    d
}

/// §I.6: "`fill_ck` loads and the ones that read nothing, holes filled".
/// Every `Db::stats` call reads no table file (ruling 1).
#[test]
fn fill_ck_and_hole_counters_match_a_hand_count() {
    let d = primed(9, 6, "e09's pages cached, scan from e06");
    assert_eq!(
        (d.fill_ck_loads, d.fill_ck_empty, d.holes_filled),
        (1, 1, 0),
        "one fill_ck load that read nothing: {d:?}"
    );
    let d = primed(1, 2, "e01's pages cached, scan from e02");
    assert_eq!(
        (d.fill_ck_loads, d.fill_ck_empty, d.holes_filled),
        (1, 0, 0),
        "one fill_ck load that read [5, 7): {d:?}"
    );
    // IL7's holes past the hint: `scan(e02, None, 2)` reads nothing for
    // the hinted entries, then holes 4 and 5, one page each.
    let fx = fx_holes(true);
    let (db, log) = fx.open(|_| {});
    fx.cold_get(&db, &log, &gkey(1, 0), "prime the key page");
    log.clear();
    let s0 = stats_io_free(&db, &log, "IL7's holes: before the scan").reads;
    db.scan(&gkey(1, 2), None, 2).expect("scan");
    let reads = fx.group_reads(&log.take());
    assert_eq!(reads, vec![(4, 1), (5, 1)], "fixture: IL7's two holes");
    let s1 = stats_io_free(&db, &log, "IL7's holes: after the scan").reads;
    let d = reads_delta(&s0, &s1);
    assert_eq!(
        (d.fill_ck_loads, d.fill_ck_empty, d.holes_filled),
        (1, 1, 2),
        "one fill_ck load reading nothing, then two holes filled: {d:?}"
    );
    db.close().expect("close");
}

/// §I.6: "carried pages read apart" (IL6's shell scan of `fx_uniform`).
/// Every `Db::stats` call reads no table file (ruling 1), so the scan's
/// one-page reads are the log's.
#[test]
fn carried_reads_apart_match_a_hand_count() {
    let fx = fx_uniform(600, true);
    let (db, log) = fx.open_shell(|o| o.block_cache_bytes = 0);
    log.clear();
    let s0 = stats_io_free(&db, &log, "the shell, before the scan").reads;
    let h0 = gluon_storage::table2::ilv_carried_reads_apart();
    let got = scan_fwd(&db, None).expect("shell scan");
    assert!(got == model_from(&fx.model, None), "the model");
    let hook = gluon_storage::table2::ilv_carried_reads_apart() - h0;
    let apart = fx
        .group_reads(&log.take())
        .iter()
        .filter(|r| r.1 == 1)
        .count() as u64;
    assert!(
        apart > 0 && hook == apart,
        "fixture: {apart} read apart, hook {hook}"
    );
    let s1 = stats_io_free(&db, &log, "the shell, after the scan").reads;
    let d = reads_delta(&s0, &s1);
    assert_eq!(
        d.carried_reads_apart, apart,
        "carried pages read apart: {d:?}"
    );
    db.close().expect("close");
}

/// §I.6: "shared pages reused by the memo". Uncached, a full forward
/// scan: every covered page of every key page is hashed or lent under the
/// memo, so the reuses are the covered pages less the hashes.
#[test]
fn memo_reuses_match_a_hand_count() {
    let fx = fx_uniform(30, false);
    let covered: u64 = fx.read().covering.values().map(|v| v.len() as u64).sum();
    let (db, _log) = fx.open(|o| o.block_cache_bytes = 0);
    let s0 = db.stats().reads;
    let h0 = hashes();
    let got = scan_fwd(&db, None).expect("scan");
    assert!(got == model_from(&fx.model, None), "the model");
    let h = hashes() - h0;
    let want = covered - h;
    assert!(
        want > 0,
        "fixture: shared pages lent under the memo ({covered} covered, {h} hashed)"
    );
    let d = reads_delta(&s0, &db.stats().reads);
    assert_eq!(
        d.memo_reuses, want,
        "memo reuses: {covered} covered pages − {h} hashes: {d:?}"
    );
    db.close().expect("close");
}
