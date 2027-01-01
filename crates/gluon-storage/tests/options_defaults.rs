//! The default options.
//!
//! - **The table:** `Options::default()` has the documented value in every
//!   compression and write-path field, and every other field is that
//!   of `Options::plain()`.
//! - **The write path**: `background` is `Threads`, `l0_stop_trigger` 20 and
//!   `compression.threads` 4; a default store on real files starts its
//!   encode workers and joins them.
//! - **The budget:** the defaults open at the default `memory_budget` (the
//!   minimum, 256 MiB) in `WriteMode::Dictionaries`. The sizes that
//!   `COMPRESSION.md` gives are read from it. The limits at that budget are exact: the largest block
//!   cache and `compression.threads` that keep dictionaries, and the largest that open. Past those the open is
//!   refused, naming `memory_budget`. Without compression a 27 MiB cache opens.
//! - **End to end:** a store opened at `Options::default()` writes
//!   packed tables, and lean ones at the
//!   bottom (seq 0); every get and a full scan give the model after a
//!   flush, after `compact_all` and after a reopen, and `Db::verify` is
//!   clean each time.
//! - **An older store under the new defaults:** `gluon-fsck --repair` (the
//!   default options) salvages every entry of a table whose footer is lost.
//!
//! Run: `cargo test -p gluon-storage --release --test options_defaults`.

mod audit_util;
mod cc_util;
mod ce_util;
mod verify_util;

use std::collections::BTreeMap;

use gluon_storage::budget::{MIN_MEMORY_BUDGET, background_reserve};
use gluon_storage::compress::{Codec, CompressionOptions, WriteMode, encode_worker_threads};
use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng, StdFs};
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Db, Error, Options, WriteBatch};

use ce_util::{Scratch, describe, is_packed, key, noise, put_all, tables, text};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

#[track_caller]
fn open(fs: &SimFs, o: Options, what: &str) -> Db {
    ce_util::open(fs, &o, what)
}

// ───────────────────────────── the table ─────────────────────────────

#[test]
fn defaults_equal_the_options_table() {
    let o = Options::default();
    assert!(o.lean_pages, "lean_pages");
    assert_eq!(o.background, Background::Threads, "background");
    assert_eq!(o.l0_stop_trigger, 20, "l0_stop_trigger");
    let c = o.compression;
    assert_eq!(c.codec, Codec::Simdlz, "compression.codec");
    assert_eq!(c.bottommost_codec, None, "compression.bottommost_codec");
    assert_eq!(c.min_value_bytes, 128, "compression.min_value_bytes");
    assert_eq!(c.threads, 4, "compression.threads");
    assert_eq!(CompressionOptions::default(), c, "the two defaults agree");
}

/// Seven fields differ from `Options::plain()`; every other one is the
/// same (`Debug` prints them all).
#[test]
fn every_other_field_is_unchanged() {
    let mut o = Options::plain();
    o.lean_pages = true;
    o.compression.codec = Codec::Simdlz;
    o.background = Background::Threads;
    o.l0_stop_trigger = 20;
    o.compression.threads = 4;
    o.entry_cache_share = 50;
    o.entry_cache_max_entry_bytes = u32::MAX;
    assert_eq!(format!("{:?}", Options::default()), format!("{o:?}"));
}

// ───────────────────────────── the budget ─────────────────────────────

#[test]
fn the_default_budget_holds_the_dictionary_mode() {
    let o = Options::default();
    assert_eq!(o.memory_budget, MIN_MEMORY_BUDGET, "the minimum budget");
    let reserve = background_reserve(&o);
    let documented =
        include_str!("../src/budget.rs").contains(&format!("({} B)", grouped(reserve)));
    assert!(
        documented,
        "`budget.rs` documents another reserve than {reserve}"
    );
    let db = open(&SimFs::new(), o, "defaults");
    assert_eq!(db.compression_mode(), WriteMode::Dictionaries, "defaults");
    assert_eq!(db.memory_usage().background.limit, reserve, "the full one");
    db.close().expect("close");

    let mut o = Options::plain();
    o.block_cache_bytes = 27 << 20;
    Db::open(verify_util::arc(&SimFs::new()), verify_util::dir(), o).expect("a 27 MiB cache opens");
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

/// `n` with thousands separators.
fn grouped(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// The cells after the first of `COMPRESSION.md`'s table row that starts
/// with `| name |`, in its "Memory" section.
#[track_caller]
fn memory_row(name: &str) -> Vec<&'static str> {
    let doc = include_str!("../../../COMPRESSION.md");
    let at = doc.find("\n## Memory\n").expect("a Memory section") + 1;
    let section = &doc[at..];
    let section = &section[..section[3..].find("\n## ").map_or(section.len(), |e| e + 3)];
    let start = format!("| {name} |");
    let mut rows = section.lines().filter(|l| l.starts_with(&start));
    let row = rows.next().unwrap_or_else(|| panic!("no row {name:?}"));
    assert!(rows.next().is_none(), "two rows {name:?}");
    row.trim_matches('|')
        .split('|')
        .skip(1)
        .map(str::trim)
        .collect()
}

/// The sizes in `COMPRESSION.md`, "Memory".
#[test]
fn the_documented_sizes_are_the_budgets() {
    let mib = |b: u64| b as f64 / f64::from(1 << 20);
    let o = Options::default();
    let mut off = o.clone();
    off.compression.codec = Codec::None;
    assert_eq!(background_reserve(&off), 24_129_808, "as in `budget.rs`");
    assert_eq!(
        memory_row("Flushes and compactions, compression off"),
        [format!("about {:.1} MiB", mib(background_reserve(&off)))]
    );
    assert_eq!(
        memory_row("Flushes and compactions, compression on, 4 threads"),
        [format!("about {:.1} MiB", mib(background_reserve(&o)))]
    );
}

/// The most of a setting that keeps dictionaries, and the most that opens: one
/// setting changed at a time, at the default budget. Each is probed at the limit
/// and one past it.
#[test]
fn the_limits_at_the_default_budget_are_exact() {
    type Set = fn(&mut Options, u64);
    let (dict, plain) = (Some(WriteMode::Dictionaries), Some(WriteMode::NoDictionary));
    let settings: [(&str, u64, u64, u64, Set); 3] = [
        (
            "block_cache_bytes",
            8_602_964,
            15_733_680,
            u64::MAX,
            |o, v| o.block_cache_bytes = v,
        ),
        ("compression.threads", 4, 7, 16, |o, v| {
            o.compression.threads = v as u8
        }),
        ("l0_stop_trigger", 24, 44, u64::MAX, |o, v| {
            o.l0_stop_trigger = v as usize
        }),
    ];
    for (name, keeps, opens, most, set) in settings {
        for (v, want) in [
            (keeps, dict),
            (keeps + 1, plain),
            (opens, plain),
            (opens + 1, None),
        ] {
            if v > most {
                continue;
            }
            let what = format!("{name} {v}");
            assert_eq!(mode_with(&what, |o| set(o, v)), want, "{what}");
        }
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

/// Value sizes: empty, small, around `min_value_bytes`, in a frame and
/// behind it, and cut values.
const SIZES: [usize; 13] = [
    0, 40, 128, 129, 600, 1_024, 1_025, 1_800, 2_500, 5_000, 20_000, 65_536, 70_000,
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

/// Every table holds packed values.
#[track_caller]
fn check_tables(fs: &SimFs, what: &str) {
    let ts = tables(fs);
    assert!(!ts.is_empty(), "{what}: no table");
    assert!(ts.iter().all(is_packed), "{what}: {}", describe(&ts));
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
    for t in tables(&fs) {
        assert!(
            t.rows().iter().all(|r| r.seq == 0),
            "{}: a bottom table under lean_pages has seq 0 throughout",
            t.name
        );
    }

    let db = open(&fs, Options::default(), "reopen after compact_all");
    check(&db, &model, "reopened after compact_all");
    db.close().expect("close");
}

// ───────────────────────────── a repair ─────────────────────────────

/// Only the options of a repair differ from those that wrote the table; without its
/// footer, nothing says how that was.
#[test]
fn a_default_repair_reads_a_table_without_its_footer() {
    const N: u64 = 200;
    let fs = SimFs::new();
    let mut r = SimRng::new(0xF1_1902);
    let pairs: Vec<_> = (0..N)
        .map(|i| (key(i), text(&mut r, 600 + 2 * i as usize)))
        .collect();
    let mut old = Options::plain();
    old.reserve_bytes = Some(0);
    let db = open(&fs, old, "the older store");
    put_all(&db, &pairs, "put");
    db.flush().expect("flush");
    db.close().expect("close");
    let ts = tables(&fs);
    assert_eq!(ts.len(), 1, "fixture: one table");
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
