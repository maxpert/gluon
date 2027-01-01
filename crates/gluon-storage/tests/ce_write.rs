//! Compaction and flush write packed tables, through the engine.
//!
//! Every test reads the table files back with the decoder of `tests/frame_util`, which shares no
//! code with the crate. What is checked:
//!
//! - **Inputs:** a compaction whose inputs are packed with a dictionary each, packed without one,
//!   raw, or mixed gives the entries of an uncompressed store (the same script with both codecs
//!   `None`), and each output is packed with a dictionary of its own.
//! - **Dictionaries:** a table under 256 KiB of candidates gets none (and still packs); a 6 MiB
//!   table of compressible values keeps one (two tables of different data train different ones);
//!   tables of random values keep none and are byte-identical to those written with compression
//!   off.
//! - **Determinism:** the same script twice writes identical bytes; every
//!   available `GLUON_SIMD` level writes the same tables (child
//!   processes of this binary, one per level).
//! - **Per-level codecs:** `codec` for flushes and for compactions with something below their
//!   output, `bottommost_codec` for those with nothing below; a flush into an empty store uses
//!   `codec`.
//! - **Flush:** an L0 table of compressible values is packed and reads back through `get`,
//!   `multi_get`, scans and `verify`; memtable reads and the WAL are unchanged (byte-identical to
//!   compression off).
//! - **`compact_all`** rewrites every table under the current codec, on
//!   and back off.
//! - **Model (differential):** seeded random ops, with the codec layer
//!   switched between opens, against a `BTreeMap`
//!   (`GLUON_CE_SEEDS`, default 3; `GLUON_CE_SEED` replays one).
//! - **Corruption:** a flipped byte anywhere in an engine-written packed
//!   table with a dictionary, or a truncated file, gives `Err` or the
//!   model's value, never a panic or a wrong value.
//!
//! How values lie in a frame and its blocks is pinned in `tests/frame_format.rs`.
//!
//! Run: `cargo test -p gluon-storage --release --test ce_write`.

mod audit_util;
mod cc_util;
mod cd_util;
mod ce_util;
mod verify_util;

use std::collections::{BTreeMap, BTreeSet};

use gluon_storage::compress::Codec;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

use ce_util::{MAX_RAW, MIN, candidate_bytes, describe, digests, for_each_seed, is_packed, key};
use ce_util::{noise, open, put_all, tables, text};
use verify_util::TableInfo;

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

fn on() -> Options {
    ce_util::on()
}

fn off() -> Options {
    ce_util::off()
}

fn model_of(pairs: &[(Vec<u8>, Vec<u8>)]) -> BTreeMap<Vec<u8>, Vec<u8>> {
    pairs.iter().cloned().collect()
}

/// `(key, seq, value)` of every entry of `ts`.
fn logical(ts: &[TableInfo]) -> Vec<(Vec<u8>, u64, Option<Vec<u8>>)> {
    ts.iter()
        .flat_map(|t| t.rows())
        .map(|r| (r.key, r.seq, r.value))
        .collect()
}

/// `t` holds exactly `values`.
fn check_rows(t: &TableInfo, values: &BTreeMap<Vec<u8>, Vec<u8>>, what: &str) {
    let rows = logical(std::slice::from_ref(t));
    assert_eq!(rows.len(), values.len(), "{what}: rows");
    for ((k, _, v), (wk, wv)) in rows.iter().zip(values) {
        assert!(
            k == wk && v.as_ref() == Some(wv),
            "{what}: the row {}",
            cc_util::show(k)
        );
    }
}

/// Writes `batches` under `w` (one flush each), then reopens under `c`
/// and runs `compact_all`. Returns the store (closed).
fn flush_then_compact(batches: &[Pairs], w: &Options, c: &Options, what: &str) -> SimFs {
    let fs = SimFs::new();
    let db = open(&fs, w, what);
    for b in batches {
        put_all(&db, b, what);
        db.flush().unwrap_or_else(|e| panic!("{what}: flush: {e}"));
    }
    db.close().unwrap();
    let db = open(&fs, c, what);
    db.compact_all()
        .unwrap_or_else(|e| panic!("{what}: compact_all: {e}"));
    db.close().unwrap();
    fs
}

/// Writes `pairs` under `o` and flushes once. Returns the store (closed).
fn flushed(pairs: &[(Vec<u8>, Vec<u8>)], o: &Options, what: &str) -> SimFs {
    let fs = SimFs::new();
    let db = open(&fs, o, what);
    put_all(&db, pairs, what);
    db.flush().unwrap_or_else(|e| panic!("{what}: flush: {e}"));
    db.close().unwrap();
    fs
}

fn only_table(fs: &SimFs, level: usize, what: &str) -> TableInfo {
    let ts = tables(fs);
    let at: Vec<_> = ts.iter().filter(|t| t.level == level).cloned().collect();
    assert_eq!(
        at.len(),
        1,
        "{what}: one table at L{level}: {}",
        describe(&ts)
    );
    at.into_iter().next().unwrap()
}

// ───────────────────────────── the inputs ─────────────────────────────

/// Three batches of about 6.4 MB of compressible values (keys `i ≡ b`
/// mod 3), the last overwriting one key in 7 of the first, and one of 200 KiB.
fn input_batches() -> Vec<Pairs> {
    let mut r = SimRng::new(0xCE_1290);
    let mut out = vec![Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for i in 0..9_600u64 {
        let n = 1_200 + r.below(1_600) as usize;
        let v = if i % 10 == 4 {
            noise(&mut r, n)
        } else {
            text(&mut r, n)
        };
        out[(i % 3) as usize].push((key(i), v));
    }
    for i in (0..9_600u64).step_by(7).filter(|i| i % 3 == 0) {
        let n = 900 + r.below(900) as usize;
        out[2].push((key(i), text(&mut r, n)));
    }
    for i in 0..100u64 {
        out[3].push((key(i * 31), text(&mut r, 2_000)));
    }
    for b in &mut out {
        b.sort();
    }
    out
}

/// Writes each batch with its codec, one flush and one open each, and then runs
/// `compact_all` under `c`. Returns the store and the dictionaries of the inputs.
fn merged(batches: &[Pairs], codecs: &[Codec], c: &Options, what: &str) -> (SimFs, BTreeSet<u64>) {
    let fs = SimFs::new();
    for (b, codec) in batches.iter().zip(codecs) {
        let mut o = off();
        o.compression.codec = *codec;
        let db = open(&fs, &o, what);
        put_all(&db, b, what);
        db.flush().unwrap();
        db.close().unwrap();
    }
    let l0 = tables(&fs);
    assert_eq!(l0.len(), 4, "{what}: fixture: {}", describe(&l0));
    let packed = l0.iter().filter(|t| is_packed(t)).count();
    let want = codecs.iter().filter(|&&c| c == Codec::Simdlz).count();
    assert_eq!(packed, want, "{what}: fixture: {}", describe(&l0));
    let dicts = l0.iter().flat_map(|t| &t.footer.codec.dicts);
    let ids = dicts.map(|d| d.dict_id).collect();
    let db = open(&fs, c, what);
    db.compact_all()
        .unwrap_or_else(|e| panic!("{what}: compact_all: {e}"));
    db.close().unwrap();
    (fs, ids)
}

/// A compaction unpacks every packed input and packs again with its output's own dictionary; the
/// entries are those of the uncompressed store.
#[test]
fn compaction_of_packed_raw_and_mixed_inputs_gives_the_uncompressed_entries() {
    let batches = input_batches();
    const P: Codec = Codec::Simdlz;
    const R: Codec = Codec::None;
    let (raw, _) = merged(&batches, &[R; 4], &off(), "uncompressed");
    let want = logical(&tables(&raw));
    // The small batch is packed without a dictionary.
    for (name, codecs, dicts) in [
        ("packed inputs", [P, P, P, P], 3),
        ("mixed inputs", [P, R, R, P], 1),
        ("raw inputs", [R; 4], 0),
    ] {
        let (fs, ids) = merged(&batches, &codecs, &on(), name);
        assert_eq!(ids.len(), dicts, "{name}: fixture: dictionaries");
        let outs = tables(&fs);
        for t in &outs {
            assert!(
                is_packed(t) && t.footer.codec.dicts.len() == 1,
                "{name}: every output is packed with its own dictionary: {}",
                describe(&outs)
            );
            assert!(
                !ids.contains(&t.footer.codec.dicts[0].dict_id),
                "{name}: output {} reuses an input's dictionary",
                t.name
            );
        }
        let got = logical(&outs);
        assert!(
            got == want,
            "{name}: the compaction's entries differ from the uncompressed store's ({} \
             against {} entries)",
            got.len(),
            want.len()
        );
        let db = open(&fs, &on(), name);
        let scan = cd_util::scan_all(&db).unwrap_or_else(|e| panic!("{name}: scan: {e}"));
        let model: Vec<_> = want
            .iter()
            .filter_map(|(k, _, v)| v.clone().map(|v| (k.clone(), v)))
            .collect();
        assert!(
            scan == model,
            "{name}: the scan differs from the uncompressed store"
        );
        db.close().unwrap();
    }
}

// ───────────────────────────── dictionaries ─────────────────────────────

/// About 6 MiB of compressible values (one in ten random): enough for a
/// prefix, the held-out values and a dictionary.
fn big_pairs(seed: u64) -> Pairs {
    let mut r = SimRng::new(seed);
    (0..3_200u64)
        .map(|i| {
            let n = 1_200 + r.below(1_600) as usize;
            let v = if i % 10 == 4 {
                noise(&mut r, n)
            } else {
                text(&mut r, n)
            };
            (key(i), v)
        })
        .collect()
}

/// `t` is packed with one dictionary, which most of its values use, and holds `values`.
fn check_dict_table(t: &TableInfo, values: &BTreeMap<Vec<u8>, Vec<u8>>, what: &str) {
    let c = &t.footer.codec;
    assert!(
        is_packed(t) && c.dicts.len() == 1 && c.dict_pages >= 1,
        "{what}: a packed table with one dictionary: {}",
        describe(std::slice::from_ref(t))
    );
    assert!(
        (1..=65_535).contains(&c.dicts[0].len),
        "{what}: the dictionary's length {}",
        c.dicts[0].len
    );
    let raw: usize = values.values().map(Vec::len).sum();
    assert!(
        c.packed_raw_bytes > raw as u64 * 3 / 4,
        "{what}: most bytes packed: {} of {raw}",
        c.packed_raw_bytes
    );
    check_rows(t, values, what);
}

/// Small tables: under 256 KiB of candidates, no dictionary; the values are still
/// packed. 250 KiB of candidates, by compaction and by flush.
#[test]
fn a_table_under_256_kib_of_candidates_has_no_dictionary() {
    let mut r = SimRng::new(0xCE_D100);
    let mut pairs: Pairs = Vec::new();
    let mut cand = 0usize;
    let mut i = 0u64;
    while cand + 2_600 < 250 << 10 {
        let n = 1_100 + r.below(1_500) as usize;
        cand += n;
        pairs.push((key(i), text(&mut r, n)));
        i += 1;
    }
    assert!(candidate_bytes(&pairs, MIN) < 256 << 10);
    let one = std::slice::from_ref(&pairs);
    let by_compaction = flush_then_compact(one, &off(), &on(), "compaction");
    let by_flush = flushed(&pairs, &on(), "flush");
    for (what, fs, level) in [("compaction", by_compaction, 1), ("flush", by_flush, 0)] {
        let t = only_table(&fs, level, what);
        assert!(
            is_packed(&t) && t.footer.codec.dicts.is_empty(),
            "{what}: packed with no dictionary: {}",
            describe(std::slice::from_ref(&t))
        );
        check_rows(&t, &model_of(&pairs), what);
    }
}

/// A 6 MiB table of compressible values keeps one dictionary, by compaction and by flush; two
/// tables of different data train different dictionaries (training is per table).
#[test]
fn a_large_compressible_table_keeps_its_own_dictionary() {
    let (a, b) = (big_pairs(0xCE_D101), big_pairs(0xCE_D102));
    let what = "6 MiB, compaction";
    let fs = flush_then_compact(std::slice::from_ref(&a), &off(), &on(), what);
    let t = only_table(&fs, 1, what);
    check_dict_table(&t, &model_of(&a), what);
    let id_a = t.footer.codec.dicts[0].dict_id;
    let what = "6 MiB, flush";
    let fs = flushed(&b, &on(), what);
    let t = only_table(&fs, 0, what);
    check_dict_table(&t, &model_of(&b), what);
    assert_ne!(
        t.footer.codec.dicts[0].dict_id, id_a,
        "two tables of different data, one dictionary"
    );
}

/// Values that do not compress are stored as they are: 6 MiB of random values (training runs, the
/// keep rule refuses) and a small table of random candidates (no training). The tables have no
/// dictionary and no packed value, hold the rows of those written without compression, and are not
/// larger. (Their keys may be packed.)
#[test]
fn random_values_keep_no_dictionary_and_are_stored_raw() {
    let mut r = SimRng::new(0xCE_D103);
    let big: Pairs = (0..3_200u64)
        .map(|i| {
            let n = 600 + r.below(3_000) as usize;
            (key(i), noise(&mut r, n))
        })
        .collect();
    let small: Pairs = (0..300u64)
        .map(|i| {
            let n = if i % 3 == 0 {
                600 + r.below(1_400) as usize
            } else {
                5 + r.below(60) as usize
            };
            (key(i), noise(&mut r, n))
        })
        .collect();
    for (name, pairs) in [("6 MiB random", &big), ("small random", &small)] {
        let what = name;
        let on_c = flush_then_compact(std::slice::from_ref(pairs), &off(), &on(), what);
        let off_c = flush_then_compact(std::slice::from_ref(pairs), &off(), &off(), what);
        let same = |on: &SimFs, off: &SimFs, level: usize, what: &str| {
            let (t, plain) = (only_table(on, level, what), only_table(off, level, what));
            let all = |t: &TableInfo| -> Vec<_> {
                let rows = t.rows().into_iter();
                rows.map(|r| (r.key, r.seq, r.value)).collect()
            };
            let blocks = t.frames().into_iter().flat_map(|f| f.blocks);
            assert!(
                t.footer.codec.dicts.is_empty() && blocks.into_iter().all(|b| b.1 == b.2),
                "{what}: no dictionary, no packed value: {}",
                describe(std::slice::from_ref(&t))
            );
            assert!(all(&t) == all(&plain), "{what}: other rows");
            assert!(
                t.pages() <= plain.pages(),
                "{what}: larger than without compression"
            );
        };
        same(&on_c, &off_c, 1, &format!("{what}, compaction"));
        let on_f = flushed(pairs, &on(), what);
        let off_f = flushed(pairs, &off(), what);
        same(&on_f, &off_f, 0, &format!("{what}, flush"));
    }
}

// ───────────────────────────── determinism ─────────────────────────────

/// Values of 600-900 B, first 60 random, then 80 compressible, twice; under 256 KiB
/// of candidates.
fn mixed_pairs() -> Pairs {
    let mut r = SimRng::new(0xCE_5C1F);
    let mut v = Vec::new();
    let mut i = 0u64;
    for (n, packable) in [(60, false), (80, true), (60, false), (80, true)] {
        for _ in 0..n {
            let len = 600 + r.below(300) as usize;
            let val = if packable {
                text(&mut r, len)
            } else {
                noise(&mut r, len)
            };
            v.push((key(i), val));
            i += 1;
        }
    }
    v
}

/// Two flushes (one with a dictionary, one of mixed values) and a
/// `compact_all`, all under compression on.
fn determinism_script() -> BTreeMap<String, u64> {
    let o = on();
    let mut big = big_pairs(0xCE_DE01);
    for (k, _) in &mut big {
        k.insert(0, b'b');
    }
    let fs = SimFs::new();
    let db = open(&fs, &o, "determinism");
    put_all(&db, &big, "determinism");
    db.flush().unwrap();
    put_all(&db, &mixed_pairs(), "determinism");
    db.flush().unwrap();
    db.compact_all().unwrap();
    db.close().unwrap();
    let ts = tables(&fs);
    assert!(
        ts.iter()
            .any(|t| is_packed(t) && t.footer.codec.dicts.len() == 1),
        "fixture: a packed table with a dictionary: {}",
        describe(&ts)
    );
    digests(&fs)
}

/// "The same compaction rerun gives identical bytes."
#[test]
fn the_same_script_twice_writes_identical_bytes() {
    let a = determinism_script();
    let b = determinism_script();
    assert_eq!(a, b, "two runs of one script");
}

/// "`GLUON_SIMD=scalar` against neon gives identical tables": this binary
/// runs the script once per available level, each in a child process with
/// `GLUON_SIMD` set (the level is fixed per process), and the tables'
/// digests must agree.
#[test]
fn every_simd_level_writes_identical_tables() {
    if std::env::var_os("GLUON_CE_CHILD").is_some() {
        let d = determinism_script();
        let line: Vec<String> = d.iter().map(|(n, h)| format!("{n}={h:016x}")).collect();
        println!("CE_DIGESTS {}", line.join(","));
        return;
    }
    let exe = std::env::current_exe().expect("current_exe");
    let mut seen: Vec<(String, String)> = Vec::new();
    for level in gluon_simd::SimdLevel::available() {
        let out = std::process::Command::new(&exe)
            .args([
                "every_simd_level_writes_identical_tables",
                "--exact",
                "--nocapture",
                "--test-threads=1",
            ])
            .env("GLUON_SIMD", level.name())
            .env("GLUON_CE_CHILD", "1")
            .output()
            .expect("run the child");
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        assert!(
            out.status.success(),
            "the child at GLUON_SIMD={} failed: {}\n{}",
            level.name(),
            stdout,
            String::from_utf8_lossy(&out.stderr)
        );
        let d = stdout
            .lines()
            // libtest may print `test <name> ... ` before the line on the
            // same line: the digests are the token after the marker.
            .find_map(|l| {
                l.split_once("CE_DIGESTS ")
                    .map(|(_, d)| d.split_whitespace().next().unwrap_or(""))
            })
            .unwrap_or_else(|| panic!("no digests from GLUON_SIMD={}: {stdout}", level.name()))
            .to_owned();
        seen.push((level.name().to_owned(), d));
    }
    assert!(
        seen.len() >= 2,
        "fixture: at least two SIMD levels here: {seen:?}"
    );
    for (l, d) in &seen[1..] {
        assert_eq!(d, &seen[0].1, "tables at {l} against {}", seen[0].0);
    }
}

// ───────────────────────────── per-level codecs ─────────────────────────────

/// Options for a small store of several levels, with these two codecs.
fn layer(name: &str, codec: Codec, bottom: Option<Codec>) -> (String, Options) {
    let mut o = on();
    o.compression.codec = codec;
    o.compression.bottommost_codec = bottom;
    o.level_base_bytes = 256 << 10;
    o.level_multiplier = 4;
    o.table_bytes = 128 << 10;
    (name.to_owned(), o)
}

fn level_pairs(seed: u64, n: u64, base: u64) -> Pairs {
    let mut r = SimRng::new(seed);
    (0..n)
        .map(|i| {
            let len = 600 + r.below(1_400) as usize;
            (key(base + i), text(&mut r, len))
        })
        .collect()
}

/// A table is written with `bottommost_codec` exactly when its writer is a compaction whose output
/// level has no table below it; a flush always uses `codec`, even into an empty store.
#[test]
fn per_level_codecs_follow_the_bottommost_rule() {
    for (name, o, flush_packs, mid_packs, bottom_packs) in [
        {
            let (n, o) = layer("simdlz everywhere", Codec::Simdlz, None);
            (n, o, true, true, true)
        },
        {
            let (n, o) = layer("bottommost only", Codec::None, Some(Codec::Simdlz));
            (n, o, false, false, true)
        },
        {
            let (n, o) = layer("bottommost raw", Codec::Simdlz, Some(Codec::None));
            (n, o, true, true, false)
        },
    ] {
        let fs = SimFs::new();
        let db = open(&fs, &o, &name);
        put_all(&db, &level_pairs(0xCE_1E01, 1_200, 0), &name);
        db.flush().unwrap();
        db.close().unwrap();
        let ts = tables(&fs);
        assert!(
            ts.len() == 1 && is_packed(&ts[0]) == flush_packs,
            "{name}: the first flush (L0 the only level) uses `codec`: {}",
            describe(&ts)
        );
        let db = open(&fs, &o, &name);
        db.compact_all().unwrap();
        put_all(&db, &level_pairs(0xCE_1E02, 40, 5_000), &name);
        db.flush().unwrap();
        db.close().unwrap();
        let ts = tables(&fs);
        let deep = ts.iter().map(|t| t.level).max().unwrap();
        assert!(
            deep >= 2,
            "{name}: fixture: compact_all moved the data to L2 or deeper: {}",
            describe(&ts)
        );
        for t in ts.iter().filter(|t| t.level == 0) {
            assert_eq!(
                is_packed(t),
                flush_packs,
                "{name}: a flush uses `codec`: {}",
                describe(&ts)
            );
        }
        let db = open(&fs, &o, &name);
        db.compact().unwrap();
        db.close().unwrap();
        let ts = tables(&fs);
        let mid: Vec<_> = ts
            .iter()
            .filter(|t| t.level > 0 && t.level < deep)
            .collect();
        assert!(
            !mid.is_empty(),
            "{name}: fixture: an output above the data: {}",
            describe(&ts)
        );
        for t in mid {
            assert_eq!(
                is_packed(t),
                mid_packs,
                "{name}: a compaction with tables below its output uses `codec`: {}",
                describe(&ts)
            );
        }
        for t in ts.iter().filter(|t| t.level == deep) {
            assert_eq!(
                is_packed(t),
                bottom_packs,
                "{name}: a compaction with nothing below uses `bottommost_codec`: {}",
                describe(&ts)
            );
        }
    }
}

// ───────────────────────────── flush ─────────────────────────────

/// An L0 table of compressible values is packed and reads back through `get`, `multi_get`, scans and `verify`.
#[test]
fn a_flushed_table_of_compressible_values_is_packed_and_reads_back() {
    let pairs = big_pairs(0xCE_9E01);
    let model = model_of(&pairs);
    let what = "flush";
    let fs = flushed(&pairs, &on(), what);
    let t = only_table(&fs, 0, what);
    check_dict_table(&t, &model, what);
    let db = open(&fs, &on(), what);
    for (k, v) in &pairs {
        cc_util::check_get(&db, k, Some(v), false, what);
    }
    let keys: Vec<&[u8]> = pairs.iter().map(|(k, _)| k.as_slice()).collect();
    let got = db
        .multi_get(&keys)
        .unwrap_or_else(|e| panic!("{what}: multi_get: {e}"));
    assert!(
        got.iter()
            .zip(&pairs)
            .all(|(g, (_, v))| g.as_ref() == Some(v)),
        "{what}: multi_get"
    );
    let scan = cd_util::scan_all(&db).unwrap_or_else(|e| panic!("{what}: scan: {e}"));
    assert!(scan == pairs, "{what}: scan");
    let r = db
        .verify()
        .unwrap_or_else(|e| panic!("{what}: verify: {e}"));
    assert!(r.is_clean(), "{what}: verify: {}", verify_util::show(&r));
    let packed: u64 = r.table_reports.iter().map(|t| t.packed_values).sum();
    assert!(
        packed > 2_000,
        "{what}: verify decoded {packed} packed values"
    );
    db.close().unwrap();
}

/// The memtables and the WAL stay raw: the WAL is byte-identical to compression off, and reads
/// before the flush answer the model.
#[test]
fn the_wal_and_memtable_reads_are_unchanged() {
    let mut r = SimRng::new(0xCE_9E02);
    let mut pairs: Pairs = (0..2_000u64)
        .map(|i| {
            let n = 1 + r.below(MIN as u64) as usize;
            (key(i), text(&mut r, n))
        })
        .collect();
    for (mut k, v) in big_pairs(0xCE_9E03) {
        k.insert(0, b'z');
        pairs.push((k, v));
    }
    let mut stores = Vec::new();
    for o in [on(), off()] {
        let what = format!("codec {:?}", o.compression.codec);
        let fs = SimFs::new();
        let db = open(&fs, &o, &what);
        put_all(&db, &pairs, &what);
        let scan = cd_util::scan_all(&db).unwrap_or_else(|e| panic!("{what}: scan: {e}"));
        assert!(scan == pairs, "{what}: a memtable scan");
        for (k, v) in pairs.iter().step_by(37) {
            cc_util::check_get(&db, k, Some(v), false, &what);
        }
        let wal = verify_util::live_segments(&verify_util::arc(&fs), verify_util::dir());
        db.close().unwrap();
        stores.push(wal);
    }
    assert!(
        stores[0] == stores[1],
        "the WAL with compression on differs from compression off"
    );
}

// ───────────────────────────── compact_all ─────────────────────────────

/// `compact_all` rewrites every table under the current settings (readers need none of the writer
/// options): on, then back off.
#[test]
fn compact_all_converts_every_table_to_the_current_codec() {
    let what = "compact_all";
    let fs = SimFs::new();
    let a = level_pairs(0xCE_CA01, 600, 0);
    let b = level_pairs(0xCE_CA02, 600, 600);
    let db = open(&fs, &off(), what);
    put_all(&db, &a, what);
    db.flush().unwrap();
    db.close().unwrap();
    let db = open(&fs, &on(), what);
    put_all(&db, &b, what);
    db.flush().unwrap();
    db.compact_all().unwrap();
    db.close().unwrap();
    let mut want: Pairs = a.iter().chain(&b).cloned().collect();
    want.sort();
    let ts = tables(&fs);
    assert!(
        ts.iter().all(is_packed),
        "{what}: on: every table packed: {}",
        describe(&ts)
    );
    // Without a write first, which would hide a call that converts nothing.
    let db = open(&fs, &off(), what);
    db.compact_all().unwrap();
    assert!(
        cd_util::scan_all(&db).unwrap() == want,
        "{what}: off: the scan"
    );
    db.close().unwrap();
    let ts = tables(&fs);
    assert!(
        ts.iter()
            .all(|t| t.footer.codec.codec_mask == 0 && t.footer.codec.dicts.is_empty()),
        "{what}: off: every table raw: {}",
        describe(&ts)
    );
}

// ───────────────────────────── the model (differential) ─────────────────────────────

const FF16: [u8; 16] = [0xFF; 16];

fn rand_value(r: &mut SimRng) -> Vec<u8> {
    match r.below(20) {
        0..=7 => {
            let n = 600 + r.below(2_400) as usize;
            text(r, n)
        }
        8..=9 => {
            let n = 600 + r.below(1_400) as usize;
            noise(r, n)
        }
        10 => {
            let n = 6_000 + r.below(20_000) as usize;
            text(r, n)
        }
        11 if r.chance(1, 8) => {
            let n = MAX_RAW + r.below(2) as usize;
            text(r, n)
        }
        _ => {
            let n = r.below(300) as usize;
            text(r, n)
        }
    }
}

fn rand_key(r: &mut SimRng) -> Vec<u8> {
    match r.below(40) {
        0 => FF16.to_vec(),
        1 => vec![0xFF; 3],
        _ => key(r.below(400)),
    }
}

fn model_opts(r: &mut SimRng) -> Options {
    let mut o = on();
    o.memtable_bytes = 1 << 20;
    o.table_bytes = 8 << 20;
    o.level_base_bytes = 1 << 20;
    o.level_multiplier = 4;
    let (codec, bottom) = match r.below(4) {
        0 => (Codec::Simdlz, None),
        1 => (Codec::None, Some(Codec::Simdlz)),
        2 => (Codec::Simdlz, Some(Codec::None)),
        _ => (Codec::None, None),
    };
    o.compression.codec = codec;
    o.compression.bottommost_codec = bottom;
    o
}

/// Seeded random ops against a `BTreeMap`, with the codec layer
/// switched at every reopen; a burst of 5 MiB now and then gives
/// tables with dictionaries. Every read answers the model; each seed ends
/// with a full scan and a clean verify, and must have verified some packed
/// values.
#[test]
fn model_with_codecs_switched_between_opens() {
    for_each_seed("model_with_codecs_switched_between_opens", 3, |seed| {
        let mut r = SimRng::new(0xCE_30DE ^ seed);
        let fs = SimFs::new();
        let mut model: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
        let mut packed_seen = 0u64;
        for cycle in 0..4 {
            let o = model_opts(&mut r);
            let ctx = format!("seed {seed} cycle {cycle} ({:?})", o.compression);
            let db = open(&fs, &o, &ctx);
            if cycle == 1 {
                // A burst of 6 MiB: tables with dictionaries once merged.
                let mut big = big_pairs(seed ^ 0xB16);
                for (k, _) in &mut big {
                    k.insert(0, b'q');
                }
                put_all(&db, &big, &ctx);
                model.extend(big);
                db.compact_all().unwrap();
            }
            for step in 0..300 {
                match r.below(100) {
                    0..=79 => {
                        let mut b = WriteBatch::new();
                        for _ in 0..1 + r.below(6) {
                            let k = rand_key(&mut r);
                            if r.chance(1, 6) {
                                b.delete(&k);
                                model.remove(&k);
                            } else {
                                let v = rand_value(&mut r);
                                b.put(&k, &v);
                                model.insert(k, v);
                            }
                        }
                        db.write(&b, r.chance(1, 4)).unwrap();
                    }
                    80..=84 => db.flush().unwrap(),
                    85..=88 => db.compact().unwrap(),
                    89 => db.compact_all().unwrap(),
                    _ => {
                        let k = rand_key(&mut r);
                        let got = db
                            .get(&k)
                            .unwrap_or_else(|e| panic!("{ctx} step {step}: get: {e}"));
                        assert!(
                            got.as_ref() == model.get(&k),
                            "{ctx} step {step}: get {} answers {:?} B, want {:?} B",
                            cc_util::show(&k),
                            got.as_ref().map(Vec::len),
                            model.get(&k).map(Vec::len)
                        );
                    }
                }
            }
            let want: Pairs = model.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            let scan = cd_util::scan_all(&db).unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
            assert!(
                scan == want,
                "{ctx}: the scan ({} pairs, want {})",
                scan.len(),
                want.len()
            );
            let rep = db.verify().unwrap_or_else(|e| panic!("{ctx}: verify: {e}"));
            assert!(rep.is_clean(), "{ctx}: verify: {}", verify_util::show(&rep));
            packed_seen += rep
                .table_reports
                .iter()
                .map(|t| t.packed_values)
                .sum::<u64>();
            db.close().unwrap();
        }
        assert!(
            packed_seen > 0,
            "seed {seed}: no packed value was ever written"
        );
    });
}

// ───────────────────────────── corruption ─────────────────────────────

/// A flipped byte anywhere in an engine-written packed table with a
/// dictionary (frames, the dictionary region, filter,
/// index, footer), or a truncated file: every read is the model's value or
/// an `Err`, never a panic and never a wrong value; `verify` returns.
#[test]
fn a_flipped_or_truncated_byte_of_an_engine_written_packed_table_is_an_error() {
    let pairs = big_pairs(0xCE_C0DE);
    let model = model_of(&pairs);
    let what = "corrupt";
    let base = flushed(&pairs, &on(), what);
    let t = only_table(&base, 0, what);
    assert!(
        is_packed(&t) && !t.footer.codec.dicts.is_empty(),
        "{what}: fixture: a packed table with a dictionary: {}",
        describe(std::slice::from_ref(&t))
    );
    let len = t.bytes.len();
    let dict_at = t.footer.codec.dict_first as usize * gluon_storage::page::PAGE_SIZE;
    let sample: Vec<&(Vec<u8>, Vec<u8>)> = pairs.iter().step_by(23).collect();
    for_each_seed(what, 12, |seed| {
        let mut r = SimRng::new(0xCE_F11F ^ seed);
        let fs = base.fork();
        let mut bytes = t.bytes.clone();
        let cut = seed % 4 == 3;
        let ctx = if cut {
            let keep = match r.below(3) {
                0 => len - 1,
                1 => len - gluon_storage::page::PAGE_SIZE,
                _ => len / 2,
            };
            bytes.truncate(keep);
            format!("{what}: truncated to {keep} of {len} B")
        } else {
            let at = match r.below(3) {
                0 => dict_at + r.below(t.footer.codec.dict_pages as u64 * 4_096) as usize,
                _ => r.below(len as u64) as usize,
            };
            bytes[at] ^= 1 << r.below(8);
            format!("{what}: byte {at} of {len} flipped")
        };
        verify_util::rewrite(&*verify_util::arc(&fs), &t.path, &bytes);
        let db =
            match cc_util::no_panic(|| Db::open(verify_util::arc(&fs), verify_util::dir(), on())) {
                Err(p) => panic!("{ctx}: open panicked: {p}"),
                Ok(Err(_)) => return,
                Ok(Ok(db)) => db,
            };
        for (k, v) in &sample {
            cc_util::check_get(&db, k, Some(v), true, &ctx);
        }
        match cc_util::no_panic(|| cd_util::scan_all(&db)) {
            Err(p) => panic!("{ctx}: scan panicked: {p}"),
            Ok(Ok(s)) => assert!(
                s.iter().all(|(k, v)| model.get(k) == Some(v)),
                "{ctx}: a scan returned a wrong value"
            ),
            Ok(Err(_)) => {}
        }
        if let Err(p) = cc_util::no_panic(|| db.verify()) {
            panic!("{ctx}: verify panicked: {p}");
        }
        drop(db);
    });
}
