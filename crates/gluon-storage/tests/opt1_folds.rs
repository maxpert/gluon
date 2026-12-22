//! Two limits that a large value or compressed values could break: the
//! prefix a table's dictionary is trained on, and repair's memory budget.
//! (The unit tests `keep_rule_t_*` in `src/compaction/pack.rs` cover the
//! rule that decides whether a table keeps its dictionary.)
//!
//! - **A training prefix cut short by a large entry:** a flush in
//!   dictionary mode whose first ~3.9 MB are compressible candidates, then
//!   a 512 KiB value (so the buffered entries plus it pass the 4 MiB + 256
//!   KiB buffer before the prefix reaches 4 MiB), then 1.5 MB more
//!   compressible candidates: the table continues past the prefix, so the
//!   keep rule has evidence, and the table gets a dictionary (slot 1) and
//!   packs values under it. The keep decision is stated with
//!   `KeepScore::keep` on the buffered candidates: trained on all but their
//!   last 256 KiB, scored on those, scaled only to the buffered candidate
//!   bytes (the smallest total the rule can use), it keeps. The control
//!   (the same data without the large value) gets a dictionary too. Under
//!   both layouts.
//! - **Repair's budget in no-dictionary mode:** repair compares its
//!   cursors' need with the background share of the mode the options open
//!   in (`budget::reserve_terms_no_dictionary` in
//!   `WriteMode::NoDictionary`), not the full reserve. A store of `n` L0
//!   ILV tables whose cursors need between the two (each 81..=97 pages:
//!   `tests/ilv_repair.rs`'s window rule) repairs at the budget that holds
//!   the full reserve, and is `OverBudget` before any write one byte under
//!   it (no-dictionary mode).
//!
//! Run: `cargo test -p gluon-storage --release --test opt1_folds`.

mod audit_util;
mod verify_util;

use gluon_storage::budget::{
    MIN_METADATA_BYTES, background_reserve, decoder_pool_bytes, reserve_terms_no_dictionary,
};
use gluon_storage::compress::{
    self, Codec, HELD_OUT_BYTES, PREFIX_BUFFER_BYTES, PREFIX_BYTES, PREFIX_ENTRY_OVERHEAD,
    ValueEncoder, WriteMode,
};
use gluon_storage::db::{Background, ValueLayout};
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::page::ValueKind;
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::table2::Table2;
use gluon_storage::{Db, Error, Options, WriteBatch};

const MIN: usize = 512;

fn text(r: &mut SimRng, n: usize) -> Vec<u8> {
    const W: [&str; 12] = [
        "gluon", "packed", "value", "stream", "carried", "slot", "verify", "budget", "page",
        "level", "flush", "table",
    ];
    let mut v = Vec::with_capacity(n + 96);
    while v.len() < n {
        let rec = format!(
            "{{\"id\":{},\"kind\":\"{}\",\"by\":\"{}{}\",\"ok\":{}}},",
            r.below(1 << 20),
            W[r.below(12) as usize],
            W[r.below(12) as usize],
            r.below(100),
            r.chance(1, 2)
        );
        v.extend_from_slice(rec.as_bytes());
    }
    v.truncate(n);
    v
}

fn noise(r: &mut SimRng, n: usize) -> Vec<u8> {
    (0..n).map(|_| r.next_u64() as u8).collect()
}

fn need(o: &Options, background: u64) -> u64 {
    (o.memtable_bytes as u64) * (o.max_imms as u64 + 1)
        + o.block_cache_bytes
        + background
        + decoder_pool_bytes(o)
        + MIN_METADATA_BYTES
}

// ───────────────────────────── a training prefix cut short ─────────────────────────────

fn f1_opts(layout: ValueLayout) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 32 << 20;
    o.wal_segment_bytes = 16 << 20;
    o.table_bytes = 64 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 128;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o.inline_value_max = 1_024;
    o.value_layout = layout;
    o.compression.codec = Codec::Simdlz;
    o.memory_budget = o.memory_budget.max(need(&o, background_reserve(&o)));
    o
}

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

fn f1_key(i: u64) -> Vec<u8> {
    format!("f1/k{i:07}").into_bytes()
}

/// The entries in key order: candidates whose buffered size (16 + key +
/// value each) ends in the window where a 512 KiB value passes the
/// buffer before the prefix reaches 4 MiB; then the large value (when
/// `large`); then 1.5 MB more candidates. Returns them and the number of
/// candidates before the large value.
fn f1_entries(large: bool) -> (Pairs, usize) {
    let mut r = SimRng::new(0x0F71_F001);
    let big = 512 << 10;
    let m_big = (PREFIX_ENTRY_OVERHEAD + f1_key(0).len() + big) as u64;
    let lo = PREFIX_BUFFER_BYTES - m_big; // above this, the big entry passes the buffer
    let hi = PREFIX_BYTES as u64; // below this, the prefix has not ended
    let aim = lo + (hi - lo) / 2;
    let mut out = Vec::new();
    let mut cum = 0u64;
    let mut i = 0u64;
    while cum < aim {
        let n = 1_000 + r.below(2_000) as usize;
        let v = text(&mut r, n);
        cum += (PREFIX_ENTRY_OVERHEAD + f1_key(i).len() + v.len()) as u64;
        out.push((f1_key(i), v));
        i += 1;
    }
    assert!(
        cum > lo && cum < hi,
        "test bug: the buffered candidates' size {cum} B is not in ({lo}, {hi})"
    );
    let before = out.len();
    if large {
        out.push((f1_key(i), noise(&mut r, big)));
    }
    i += 1;
    let mut more = 0usize;
    while more < 1_500_000 {
        let n = 1_000 + r.below(2_000) as usize;
        let v = text(&mut r, n);
        more += v.len();
        out.push((f1_key(i), v));
        i += 1;
    }
    (out, before)
}

/// The keep rule on the buffered candidates (CA's `keep`): trained on all
/// but the last 256 KiB of them, scored on those, `T` the buffered
/// candidate bytes alone.
fn keep_on_buffered(cands: &[&[u8]]) -> bool {
    let mut held_from = cands.len();
    let mut held_bytes = 0usize;
    while held_from > 0 && held_bytes + cands[held_from - 1].len() <= HELD_OUT_BYTES {
        held_from -= 1;
        held_bytes += cands[held_from].len();
    }
    let (samples, held) = cands.split_at(held_from);
    let d = compress::train(samples, MIN)
        .expect("train")
        .expect("test bug: the samples train a dictionary");
    let mut enc = ValueEncoder::new().expect("encoder");
    let s = compress::score_dictionary(&mut enc, &d, held, MIN);
    let t: u64 = cands.iter().map(|v| v.len() as u64).sum();
    s.keep(d.as_bytes().len(), t)
}

/// One flush of `pairs` under `layout`; the table's dictionary count and
/// its packed entries under slot 1 and slot 0.
fn f1_flush(layout: ValueLayout, pairs: &[(Vec<u8>, Vec<u8>)], what: &str) -> (usize, u64, u64) {
    let fs = SimFs::new();
    let o = f1_opts(layout);
    let db = Db::open(verify_util::arc(&fs), verify_util::dir(), o).expect("open");
    assert_eq!(
        db.compression_mode(),
        WriteMode::Dictionaries,
        "{what}: fixture: dictionary mode"
    );
    let mut b = WriteBatch::new();
    let mut bytes = 0;
    for (k, v) in pairs {
        b.put(k, v);
        bytes += k.len() + v.len();
        if bytes > 1 << 20 {
            db.write(&b, false).expect("write");
            b = WriteBatch::new();
            bytes = 0;
        }
    }
    db.write(&b, false).expect("write");
    db.flush().expect("flush");
    db.close().expect("close");
    let ts = verify_util::sim_tables(&fs);
    assert_eq!(ts.len(), 1, "{what}: fixture: one flushed table");
    let t = &ts[0];
    let dfs = verify_util::arc(&fs);
    let table = Table2::open(&dfs, &t.path, t.pages(), t.identity()).expect("open table");
    let mut it = table.iter();
    let (mut d1, mut d0) = (0u64, 0u64);
    while let Some(e) = it.next().expect("read table") {
        if matches!(e.kind, ValueKind::PackedValue | ValueKind::PackedRun) {
            if e.dict == 0 {
                d0 += 1;
            } else {
                d1 += 1;
            }
        }
    }
    (t.footer.codec.dicts.len(), d1, d0)
}

/// CE fold 1: "A prefix cut short by a large entry (over about 256 KiB,
/// near the 4 MiB mark) ends buffering with no held-out entry, so a table
/// that continues gets slot 0."
#[test]
fn a_prefix_cut_short_by_a_large_entry_still_gets_a_dictionary() {
    let (with_big, before) = f1_entries(true);
    let cands: Vec<&[u8]> = with_big[..before]
        .iter()
        .map(|(_, v)| v.as_slice())
        .filter(|v| v.len() > MIN && v.len() <= 65_536)
        .collect();
    assert!(
        keep_on_buffered(&cands),
        "test bug: CA's keep rule must keep a dictionary on the buffered candidates"
    );
    let (control, _) = f1_entries(false);
    for layout in [ValueLayout::Runs, ValueLayout::Interleaved { max_back: 4 }] {
        let what = format!("{layout:?}, no large value (control)");
        let (dicts, d1, _) = f1_flush(layout, &control, &what);
        assert!(
            dicts == 1 && d1 > 0,
            "{what}: fixture: the same candidates without the large value keep a dictionary \
             (dicts {dicts}, {d1} values under it)"
        );
        let what = format!("{layout:?}, a 512 KiB value at the 3.9 MB mark");
        let (dicts, d1, d0) = f1_flush(layout, &with_big, &what);
        assert!(
            dicts == 1 && d1 > 0,
            "{what}: the table continues past the prefix, its candidates are compressible \
             (the keep rule keeps on them): want a dictionary, got dict_count {dicts} with {d1} \
             values under slot 1 and {d0} under slot 0"
        );
    }
}

// ───────────────────────────── repair's budget ─────────────────────────────

/// `tests/ilv_verify_util`'s `small_opts`, under ILV `max_back` 4.
fn r_small_opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 8 << 20;
    o.max_imms = 1;
    o.l0_compaction_trigger = 1;
    o.l0_stop_trigger = 1;
    o.table_bytes = 64 << 10;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o.value_layout = ValueLayout::Interleaved { max_back: 4 };
    o
}

/// `tests/ilv_verify_util::named::l0_store`: `tables` L0 tables, each one
/// flush of 16 entries, the first 5 of 60,000 B (so each table has 64
/// value pages or more: an 81-page window and a 16-page owned buffer).
fn r_l0_store(tables: u64) -> SimFs {
    let fs = SimFs::new();
    let mut o = r_small_opts();
    o.l0_compaction_trigger = 128;
    o.l0_stop_trigger = 128;
    o.table_bytes = 64 << 20;
    let db = Db::open(verify_util::arc(&fs), verify_util::dir(), o).expect("open");
    for t in 0..tables {
        let mut b = WriteBatch::new();
        for i in 0..16usize {
            let n = if i < 5 { 60_000 } else { 1 };
            b.put(
                format!("w{t:04}/e{i:02}").as_bytes(),
                &verify_util::fill(t << 8 | i as u64, n),
            );
        }
        db.write(&b, true).expect("write");
        db.flush().expect("flush");
    }
    assert_eq!(
        db.shape().tables.first().copied(),
        Some(tables as usize),
        "test bug: want {tables} L0 tables"
    );
    db.close().expect("close");
    fs
}

/// The repair options: codec on, a block cache big enough that every
/// need is over the 256 MiB minimum budget, `budget` bytes.
fn r_opts(budget: Option<u64>) -> Options {
    let mut o = r_small_opts();
    o.compression.codec = Codec::Simdlz;
    o.block_cache_bytes = 300 << 20;
    o.memory_budget = budget.unwrap_or_else(|| need(&o, background_reserve(&o)));
    o
}

/// CE fold 3: "`repair.rs:986` checks the need against the full
/// `budget::background_reserve` term, which is not write-mode aware
/// (NoDictionary)."
#[test]
fn repair_budget_check_uses_the_write_modes_share() {
    let full_o = r_opts(None);
    let full_share = background_reserve(&full_o);
    let (nf, nc) = reserve_terms_no_dictionary(&full_o);
    let nd_share = nf + nc;
    let full_budget = full_o.memory_budget;
    let nd_o = r_opts(Some(full_budget - 1));
    // The modes, on a scratch store.
    for (o, mode) in [
        (&full_o, WriteMode::Dictionaries),
        (&nd_o, WriteMode::NoDictionary),
    ] {
        let db = Db::open(
            verify_util::arc(&SimFs::new()),
            verify_util::dir(),
            o.clone(),
        )
        .expect("fixture: the repair options open");
        assert_eq!(db.compression_mode(), mode, "fixture: the write mode");
        db.close().expect("close");
    }
    let page = 4_096u64;
    let n = nd_share / (81 * page) + 1;
    assert!(
        n * 81 * page > nd_share && n * 97 * page <= full_share,
        "test bug: {n} cursors of 81..=97 pages must need more than the no-dictionary share \
         {nd_share} B and at most the full {full_share} B"
    );
    let fs = r_l0_store(n);
    // Dictionaries mode: the need fits the full share.
    let mut ro = RepairOptions::new(full_o.clone());
    ro.rebuild_manifest = false;
    let r = repair(verify_util::arc(&fs), verify_util::dir(), &ro);
    assert!(
        r.is_ok(),
        "{n} cursors in dictionary mode (share {full_share} B): repair must run: {:?}",
        r.err()
    );
    // A fresh copy of the store for the refusal.
    let fs = r_l0_store(n);
    let before = verify_util::image(&*verify_util::arc(&fs), verify_util::dir());
    match repair(
        verify_util::arc(&fs),
        verify_util::dir(),
        &RepairOptions::new(nd_o),
    ) {
        Err(Error::OverBudget(_)) => {}
        other => panic!(
            "{n} cursors needing more than the no-dictionary share {nd_share} B (budget one \
             under the full reserve's, NoDictionary): want OverBudget, got {:?}",
            other.map(|r| r.lost())
        ),
    }
    assert!(
        verify_util::image(&*verify_util::arc(&fs), verify_util::dir()) == before,
        "a repair refused OverBudget changed the store"
    );
}
