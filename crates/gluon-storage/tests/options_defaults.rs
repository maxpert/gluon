//! Slice FLIP1 (design 06 revision 7, §I.6, §I.8): the default flip.
//!
//! - **The table:** `Options::default()` equals §I.6's options table, field
//!   by field, and every other field is what it was before the flip
//!   (`Options::legacy_runs()`).
//! - **The write path** (slice DEF1): `background` is `Threads`,
//!   `l0_stop_trigger` 20 and `compression.threads` 4; a default store on
//!   real files starts its encode workers and joins them.
//! - **The budget:** the defaults open at the default `memory_budget` (the
//!   minimum, 256 MiB) in `WriteMode::Dictionaries`. The limits
//!   `COMPRESSION.md` gives for that budget are exact: the largest block
//!   cache, `compression.threads` and `compression.decoder_contexts` that
//!   keep dictionaries, and the largest that open. Past those the open is
//!   refused, naming `memory_budget`; a 32 MiB cache opened before the flip.
//! - **End to end:** a store opened at `Options::default()` writes
//!   interleaved, packed tables with `C` = 1,024, and lean ones at the
//!   bottom (seq 0); every get and a full scan give the model after a
//!   flush, after `compact_all` and after a reopen, and `Db::verify` is
//!   clean each time.
//! - **An older store under the new defaults:** `gluon-fsck --repair` (the
//!   default options) salvages every entry of a table written with `C` =
//!   512 whose footer is lost, though no other footer of the store names
//!   that cutoff.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test options_defaults`.

mod audit_util;
mod cc_util;
mod cd_util;
mod ce_util;
mod verify_util;

use std::collections::BTreeMap;

use gluon_storage::budget::{MIN_MEMORY_BUDGET, background_reserve};
use gluon_storage::compress::{Codec, CompressionOptions, WriteMode, encode_worker_threads};
use gluon_storage::db::{Background, ValueLayout};
use gluon_storage::fs::{SimFs, SimRng, StdFs};
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Db, Error, Options, WriteBatch};

use ce_util::{Scratch, describe, entries, is_packed, key, noise, put_all, tables, text};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

#[track_caller]
fn open(fs: &SimFs, o: Options, what: &str) -> Db {
    ce_util::open(fs, &o, what)
}

// ───────────────────────────── the table ─────────────────────────────

#[test]
fn defaults_equal_the_options_table() {
    let o = Options::default();
    assert_eq!(
        o.value_layout,
        ValueLayout::Interleaved { max_back: 4 },
        "value_layout"
    );
    assert_eq!(o.interleave_get_pages, 8, "interleave_get_pages");
    assert_eq!(o.inline_value_max, 1_024, "inline_value_max");
    assert!(o.lean_pages, "lean_pages");
    assert_eq!(o.key_page_share, 50, "key_page_share");
    assert_eq!(o.old_version_inline_max, 0, "old_version_inline_max");
    assert_eq!(o.background, Background::Threads, "background");
    assert_eq!(o.l0_stop_trigger, 20, "l0_stop_trigger");
    let c = o.compression;
    assert_eq!(c.codec, Codec::Simdlz, "compression.codec");
    assert_eq!(c.bottommost_codec, None, "compression.bottommost_codec");
    assert_eq!(c.min_value_bytes, 512, "compression.min_value_bytes");
    assert_eq!(c.threads, 4, "compression.threads");
    assert_eq!(c.decoder_contexts, 8, "compression.decoder_contexts");
    assert_eq!(CompressionOptions::default(), c, "the two defaults agree");
}

/// The flip changed four fields and slice DEF1 three; every other one,
/// those §I.6 does not name included, is the default from before them (`Debug` prints them all).
#[test]
fn every_other_field_is_unchanged() {
    let mut o = Options::legacy_runs();
    o.value_layout = ValueLayout::Interleaved { max_back: 4 };
    o.inline_value_max = 1_024;
    o.lean_pages = true;
    o.compression.codec = Codec::Simdlz;
    o.background = Background::Threads;
    o.l0_stop_trigger = 20;
    o.compression.threads = 4;
    assert_eq!(format!("{:?}", Options::default()), format!("{o:?}"));
}

// ───────────────────────────── the budget ─────────────────────────────

#[test]
fn the_default_budget_holds_the_dictionary_mode() {
    let o = Options::default();
    assert_eq!(o.memory_budget, MIN_MEMORY_BUDGET, "the minimum budget");
    let reserve = background_reserve(&o);
    assert_eq!(reserve, 38_889_772, "the reserve `budget.rs` documents");
    let db = open(&SimFs::new(), o, "defaults");
    assert_eq!(db.compression_mode(), WriteMode::Dictionaries, "defaults");
    assert_eq!(db.memory_usage().background.limit, reserve, "the full one");
    db.close().expect("close");

    let mut o = Options::legacy_runs();
    o.block_cache_bytes = 32 << 20;
    Db::open(verify_util::arc(&SimFs::new()), verify_util::dir(), o)
        .expect("32 MiB opened before the flip");
}

/// The mode a store of `Options::default()` with `set` applied opens in at
/// the default budget; `None` if the open is refused, naming
/// `memory_budget`.
#[track_caller]
fn mode_with(what: &str, set: impl FnOnce(&mut Options)) -> Option<WriteMode> {
    let mut o = Options::default();
    // Disk only: no share depends on it.
    o.reserve_bytes = Some(0);
    set(&mut o);
    match Db::open(verify_util::arc(&SimFs::new()), verify_util::dir(), o) {
        Ok(db) => {
            let mode = db.compression_mode();
            db.close().expect("close");
            Some(mode)
        }
        Err(Error::InvalidArgument(m)) if m.contains("memory_budget") => None,
        Err(e) => panic!("{what}: want a mode or a budget refusal, got {e:?}"),
    }
}

/// The limits in `COMPRESSION.md`, "Memory": one setting changed at a time,
/// at the default budget. Each is probed at the limit and one past it.
#[test]
fn the_documented_limits_at_the_default_budget_are_exact() {
    let (dict, plain) = (Some(WriteMode::Dictionaries), Some(WriteMode::NoDictionary));
    for (bytes, want) in [
        (9_865_180, dict),
        (9_865_181, plain),
        (21_268_568, plain),
        (21_268_569, None),
    ] {
        let what = format!("block_cache_bytes {bytes}");
        let got = mode_with(&what, |o| o.block_cache_bytes = bytes);
        assert_eq!(got, want, "{what}");
    }
    for (threads, want) in [(4, dict), (5, plain), (8, plain), (9, None)] {
        let what = format!("compression.threads {threads}");
        let got = mode_with(&what, |o| o.compression.threads = threads);
        assert_eq!(got, want, "{what}");
    }
    // 64 is the most `compression.decoder_contexts` accepts.
    for (contexts, want) in [(15, dict), (16, plain), (64, plain)] {
        let what = format!("compression.decoder_contexts {contexts}");
        let got = mode_with(&what, |o| o.compression.decoder_contexts = contexts);
        assert_eq!(got, want, "{what}");
    }
}

// ───────────────────────────── the workers ─────────────────────────────

/// Real files: a simulated file system never starts encode workers, so no
/// other test of this file moves the count.
#[test]
fn a_default_store_starts_its_encode_workers_and_joins_them() {
    let scratch = Scratch::new("def1-workers");
    let open = |name: &str| {
        let mut o = Options::default();
        o.reserve_bytes = Some(0);
        Db::open(std::sync::Arc::new(StdFs), &scratch.0.join(name), o).expect("open")
    };
    let db = open("closed");
    assert_eq!(encode_worker_threads(), 4, "after open");
    db.close().expect("close");
    assert_eq!(encode_worker_threads(), 0, "after close");
    let db = open("dropped");
    assert_eq!(encode_worker_threads(), 4, "after the second open");
    drop(db);
    assert_eq!(encode_worker_threads(), 0, "after drop");
}

// ───────────────────────────── end to end ─────────────────────────────

/// Value sizes: empty, small, around `min_value_bytes` and `C`, value
/// pages, the largest packable value and the large region.
const SIZES: [usize; 12] = [
    0, 40, 512, 600, 1_024, 1_025, 1_800, 2_500, 5_000, 20_000, 65_536, 70_000,
];

/// Value `i` of `round`: one in five is noise, the rest text.
fn value(r: &mut SimRng, i: u64, round: u64) -> Vec<u8> {
    let n = SIZES[((i + round) % SIZES.len() as u64) as usize];
    if i % 5 == 3 { noise(r, n) } else { text(r, n) }
}

/// Every get (and an absent key's) and a full scan give `model`; the
/// store verifies clean.
#[track_caller]
fn check(db: &Db, model: &Model, what: &str) {
    for (k, v) in model {
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{what}: get {}: {e}", String::from_utf8_lossy(k)));
        assert!(
            got.as_ref() == Some(v),
            "{what}: get {}: got {:?} B, want {} B",
            String::from_utf8_lossy(k),
            got.map(|g| g.len()),
            v.len()
        );
    }
    assert_eq!(db.get(b"absent").expect("get"), None, "{what}: absent");
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{what}: scan: {e}"));
    assert_eq!(got.len(), model.len(), "{what}: pairs scanned");
    for ((gk, gv), (k, v)) in got.iter().zip(model) {
        assert!(
            gk == k && gv == v,
            "{what}: the scan differs at {}",
            String::from_utf8_lossy(k)
        );
    }
    let r = db.verify().expect("verify");
    assert!(r.is_clean(), "{what}: verify: {:?}", r.problems);
}

/// Every table is interleaved, has `C` = 1,024 and holds packed values.
#[track_caller]
fn check_tables(fs: &SimFs, what: &str) {
    let ts = tables(fs);
    assert!(!ts.is_empty(), "{what}: no table");
    for t in &ts {
        assert!(
            t.footer.ilv_map_pages > 0 && t.footer.inline_max == 1_024 && is_packed(t),
            "{what}: {} is not an interleaved, packed table with C 1,024: {}",
            t.name,
            describe(&ts)
        );
    }
}

#[test]
fn a_default_store_writes_reads_and_verifies() {
    let fs = SimFs::new();
    let mut r = SimRng::new(0xF1_1901);
    let mut model = Model::new();
    let db = open(&fs, Options::default(), "new");
    for round in 0..2u64 {
        // The second round overwrites the odd keys below 300, deletes some
        // of the even ones and adds 300..400.
        let ids: Vec<u64> = if round == 0 {
            (0..300).collect()
        } else {
            (1..300).step_by(2).chain(300..400).collect()
        };
        let pairs: Vec<_> = ids
            .into_iter()
            .map(|i| (key(i), value(&mut r, i, round)))
            .collect();
        put_all(&db, &pairs, "put");
        model.extend(pairs);
        if round == 1 {
            let mut b = WriteBatch::new();
            for i in (0..300).step_by(20) {
                b.delete(&key(i));
                model.remove(&key(i));
            }
            db.write(&b, true).expect("deletes");
        }
        db.flush().expect("flush");
        check(&db, &model, &format!("round {round}, flushed"));
    }
    db.close().expect("close");
    check_tables(&fs, "flushed");

    let db = open(&fs, Options::default(), "reopen after the flushes");
    check(&db, &model, "reopened after the flushes");
    db.compact_all().expect("compact_all");
    check(&db, &model, "compacted");
    db.close().expect("close");
    check_tables(&fs, "compacted");
    let dyn_fs = verify_util::arc(&fs);
    for t in tables(&fs) {
        assert!(
            entries(&dyn_fs, &t, "compacted").iter().all(|e| e.seq == 0),
            "{}: a bottom table under lean_pages has seq 0 throughout",
            t.name
        );
    }

    let db = open(&fs, Options::default(), "reopen after compact_all");
    check(&db, &model, "reopened after compact_all");
    db.close().expect("close");
}

// ───────────────────────────── an older store ─────────────────────────────

/// Values of 600 to 999 bytes are out of line at `C` = 512 and would be
/// inline at 1,024, so a key page of the old table parses only under 512.
#[test]
fn a_default_repair_reads_a_pre_flip_table_without_its_footer() {
    const N: u64 = 200;
    let fs = SimFs::new();
    let mut r = SimRng::new(0xF1_1902);
    let pairs: Vec<_> = (0..N)
        .map(|i| (key(i), text(&mut r, 600 + 2 * i as usize)))
        .collect();
    let mut old = Options::legacy_runs();
    old.reserve_bytes = Some(0);
    let db = open(&fs, old, "the older store");
    put_all(&db, &pairs, "put");
    db.flush().expect("flush");
    db.close().expect("close");
    let ts = tables(&fs);
    assert_eq!(ts.len(), 1, "fixture: one table");
    assert_eq!(ts[0].footer.inline_max, 512, "fixture: C");
    let mut bytes = ts[0].bytes.clone();
    let at = bytes.len() - 4_096 + 0x200;
    bytes[at] ^= 1;
    verify_util::rewrite(&fs, &ts[0].path, &bytes);

    let rep = repair(
        verify_util::arc(&fs),
        verify_util::dir(),
        &RepairOptions::default(),
    )
    .expect("repair");
    assert_eq!(rep.tables.len(), 1, "{rep:?}");
    assert_eq!(rep.tables[0].entries_recovered, N, "{rep:?}");
    assert!(!rep.lost(), "{rep:?}");

    let db = open(&fs, Options::default(), "repaired");
    check(&db, &pairs.into_iter().collect(), "repaired");
    db.close().expect("close");
}
