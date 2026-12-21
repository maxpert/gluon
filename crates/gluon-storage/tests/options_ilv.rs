//! Slice OPT1 (design 06 revision 7, §I.6, §I.8 OPT1): every `Options`
//! field of §I.6, validated at open; any setting written, any setting
//! read; no POC switch left.
//!
//! - **Defaults unchanged** (FLIP1 changes them, not this slice):
//!   `value_layout` `Runs`, both codecs `None`, `inline_value_max` 512,
//!   `old_version_inline_max` 0, `key_page_share` 50, `lean_pages` false,
//!   `interleave_get_pages` 8, `min_value_bytes` 512, `threads` 2.
//! - **The decoder pool's default (speed item 3, maintainer's scope
//!   addition):** `compression.decoder_contexts` defaults to 8
//!   (`DEFAULT_DECODER_CONTEXTS`), and the budget's decoder-pool term
//!   follows it (`8 × DECODER_CONTEXT_BYTES`, limit and live at open).
//! - **Validation at open (§I.6 rule 1):** each bound of each field opens;
//!   each out-of-range value is `InvalidArgument` naming the field and
//!   the range (`lo..=hi`, with or without thousands separators; for
//!   `old_version_inline_max` the range is `0..=inline_value_max`, its
//!   value or its name). Nothing is clamped: an out-of-range value never
//!   opens.
//! - **Readers need no writer option (§I.6 rule 2):** a store written
//!   under each of six settings (layouts, cutoffs, lean pages, codecs,
//!   `min_value_bytes`, threads, and the reader knobs) opens and reads
//!   under every one of the six: every get, a `multi_get`, forward and
//!   reverse scans equal the model, and `Db::verify` is clean.
//! - **Writer options switched between flushes:** seeded runs reopen the
//!   store with random writer options before each flush (and some
//!   compactions); after each step the store equals the model, and at the
//!   end it verifies clean. `GLUON_OPT1_SEEDS` (default 3),
//!   `GLUON_OPT1_SEED` replays one; every failure names its seed.
//! - **No POC switch (R15, §I.6):** over `crates/gluon-storage/src`, no
//!   `GLUON_POC` / `poc_` name and none of the POC's statics
//!   (`ILV_MAX_BACK`, `ILV_GET_PAGES`, `PACK_MIN`, `LEAN`, `HOOK`, the
//!   reader gate); no process-wide mutable `static` outside a short
//!   allowlist of counters and read-path switches that write no byte; no
//!   environment read outside test code but `GLUON_PREFETCH` and
//!   `GLUON_BURST_CAP` (read-path switches: they change no byte and decide
//!   no layout).
//! - **The region knobs are gone (§I.6):** no `value_region` or
//!   `region_fill` name in any `.rs` file under `crates/`.
//!
//! Keys include `0xFF` keys of 1, 16 and 1,024 bytes; values cover 0 B,
//! every cutoff's edge (511-513, 1,023-1,025, 2,047-2,049), the largest
//! packable (65,536 B) and the large region (above it).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test options_ilv`.

mod audit_util;
mod verify_util;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gluon_storage::budget::{MIN_METADATA_BYTES, background_reserve, decoder_pool_bytes};
use gluon_storage::compress::{
    Codec, CompressionOptions, DECODER_CONTEXT_BYTES, DEFAULT_DECODER_CONTEXTS,
};
use gluon_storage::db::{Background, ValueLayout};
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Error, IterOptions, Options, WriteBatch};

// ───────────────────────────── shared ─────────────────────────────

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

const WORDS: [&str; 12] = [
    "gluon", "packed", "value", "stream", "carried", "slot", "verify", "budget", "page", "level",
    "flush", "table",
];

fn text(r: &mut SimRng, n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n + 96);
    while v.len() < n {
        let rec = format!(
            "{{\"id\":{},\"kind\":\"{}\",\"by\":\"{}{}\"}},",
            r.below(1 << 20),
            WORDS[r.below(12) as usize],
            WORDS[r.below(12) as usize],
            r.below(100)
        );
        v.extend_from_slice(rec.as_bytes());
    }
    v.truncate(n);
    v
}

fn noise(r: &mut SimRng, n: usize) -> Vec<u8> {
    (0..n).map(|_| r.next_u64() as u8).collect()
}

/// The value sizes every store holds: 0 B, small, every cutoff's edges,
/// run and stream values, the largest packable and the large region.
const SIZES: [usize; 22] = [
    0, 1, 63, 64, 65, 300, 511, 512, 513, 1_023, 1_024, 1_025, 2_047, 2_048, 2_049, 3_000, 9_000,
    30_000, 65_535, 65_536, 65_537, 70_000,
];

/// Value `i` of round `round`: size `SIZES[i % len]`, text (compressible)
/// or, one in three, noise.
fn value(i: u64, round: u64) -> Vec<u8> {
    let mut r = SimRng::new(0x0F71_0000 ^ (round << 32) ^ i);
    let n = SIZES[(i as usize + round as usize) % SIZES.len()];
    if i % 3 == 2 {
        noise(&mut r, n)
    } else {
        text(&mut r, n)
    }
}

fn key(i: u64) -> Vec<u8> {
    format!("opt1/k{i:05}").into_bytes()
}

/// `0xFF` keys of 1, 16 and 1,024 bytes (`MAX_KEY_LEN`).
fn ff_keys() -> Vec<Vec<u8>> {
    vec![vec![0xFF; 1], vec![0xFF; 16], vec![0xFF; 1_024]]
}

/// Keys no store holds.
fn absent_keys() -> Vec<Vec<u8>> {
    vec![
        Vec::new(),
        b"a".to_vec(),
        b"opt1/k".to_vec(),
        b"opt1/k00003x".to_vec(),
        b"opt1/k99999".to_vec(),
        vec![0xFF; 2],
        vec![0xFE; 1_024],
    ]
}

/// The base options: `Inline` background, compactions only when asked,
/// no `RESERVE`, a 4 MiB block cache.
fn base() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 8 << 20;
    o.wal_segment_bytes = 4 << 20;
    o.table_bytes = 4 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 128;
    o.block_cache_bytes = 4 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o
}

/// Raises `o.memory_budget` (never lowers it) so the shares fit.
fn fit_budget(o: &mut Options) {
    let need = (o.memtable_bytes as u64) * (o.max_imms as u64 + 1)
        + o.block_cache_bytes
        + background_reserve(o)
        + decoder_pool_bytes(o)
        + MIN_METADATA_BYTES;
    o.memory_budget = o.memory_budget.max(need);
}

fn open(fs: &SimFs, o: &Options) -> gluon_storage::Result<Db> {
    let mut o = o.clone();
    fit_budget(&mut o);
    Db::open(verify_util::arc(fs), verify_util::dir(), o)
}

#[track_caller]
fn open_ok(fs: &SimFs, o: &Options, what: &str) -> Db {
    open(fs, o).unwrap_or_else(|e| panic!("{what}: open: {e}"))
}

fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{:?}…({} B)", String::from_utf8_lossy(&k[..24]), k.len())
    } else {
        format!("{:?}", String::from_utf8_lossy(k))
    }
}

/// Every read of `db` equals `model`: each key's get (and absent keys'),
/// one `multi_get` of them all, a forward and a reverse scan; and
/// `Db::verify` is clean.
#[track_caller]
fn check_store(db: &Db, model: &Model, what: &str) {
    let mut keys: Vec<Vec<u8>> = model.keys().cloned().collect();
    keys.extend(absent_keys());
    for k in &keys {
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{what}: get {}: {e}", show(k)));
        assert!(
            got.as_ref() == model.get(k),
            "{what}: get {}: got {:?} B, want {:?} B",
            show(k),
            got.as_ref().map(Vec::len),
            model.get(k).map(Vec::len)
        );
    }
    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let got = db
        .multi_get(&refs)
        .unwrap_or_else(|e| panic!("{what}: multi_get: {e}"));
    for (k, g) in keys.iter().zip(&got) {
        assert!(
            g.as_ref() == model.get(k),
            "{what}: multi_get {}: got {:?} B, want {:?} B",
            show(k),
            g.as_ref().map(Vec::len),
            model.get(k).map(Vec::len)
        );
    }
    let want: Vec<(Vec<u8>, Vec<u8>)> = model.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let fwd = scan(db, false).unwrap_or_else(|e| panic!("{what}: forward scan: {e}"));
    same_pairs(&fwd, &want, &format!("{what}: forward scan"));
    let mut rev = scan(db, true).unwrap_or_else(|e| panic!("{what}: reverse scan: {e}"));
    rev.reverse();
    same_pairs(&rev, &want, &format!("{what}: reverse scan"));
    let r = db
        .verify()
        .unwrap_or_else(|e| panic!("{what}: verify returned Err: {e}"));
    assert!(
        r.is_clean(),
        "{what}: verify: {} problems: {:?}",
        r.problems_total,
        r.problems.iter().take(8).collect::<Vec<_>>()
    );
}

#[track_caller]
fn same_pairs(got: &[(Vec<u8>, Vec<u8>)], want: &[(Vec<u8>, Vec<u8>)], what: &str) {
    if got == want {
        return;
    }
    let at = got
        .iter()
        .zip(want)
        .position(|(a, b)| a != b)
        .unwrap_or(got.len().min(want.len()));
    panic!(
        "{what}: {} pairs, want {}; first difference at {at}: got {:?}, want {:?}",
        got.len(),
        want.len(),
        got.get(at).map(|p| (show(&p.0), p.1.len())),
        want.get(at).map(|p| (show(&p.0), p.1.len()))
    );
}

fn scan(db: &Db, reverse: bool) -> gluon_storage::Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let mut it = db.iter(IterOptions::default())?;
    if reverse {
        it.seek_to_last()?;
    } else {
        it.seek_to_first()?;
    }
    let mut out = Vec::new();
    while it.valid() {
        let k = it.key().expect("valid: a key").to_vec();
        let v = it.value().expect("valid: a value").to_vec();
        out.push((k, v));
        if reverse {
            it.prev()?;
        } else {
            it.next()?;
        }
    }
    Ok(out)
}

// ───────────────────────────── defaults ─────────────────────────────

/// §I.8: "the slice lands with `value_layout` defaulting to `Runs`; no
/// default changes before FLIP1".
#[test]
fn defaults_are_unchanged_before_flip1() {
    let o = Options::default();
    assert_eq!(o.value_layout, ValueLayout::Runs, "value_layout");
    assert_eq!(o.compression.codec, Codec::None, "compression.codec");
    assert_eq!(
        o.compression.bottommost_codec, None,
        "compression.bottommost_codec"
    );
    assert_eq!(o.inline_value_max, 512, "inline_value_max (1,024 at FLIP1)");
    assert_eq!(o.old_version_inline_max, 0, "old_version_inline_max");
    assert_eq!(o.key_page_share, 50, "key_page_share");
    assert!(!o.lean_pages, "lean_pages (true at FLIP1)");
    assert_eq!(o.interleave_get_pages, 8, "interleave_get_pages");
    assert_eq!(o.compression.min_value_bytes, 512, "min_value_bytes");
    assert_eq!(o.compression.threads, 2, "compression.threads");
}

/// maintainer's scope addition (speed item 3): the decoder pool's
/// default is 8 contexts, and the budget's pool term follows it.
#[test]
fn decoder_contexts_default_to_8_and_the_pool_term_follows() {
    assert_eq!(DEFAULT_DECODER_CONTEXTS, 8, "DEFAULT_DECODER_CONTEXTS");
    assert_eq!(
        CompressionOptions::default().decoder_contexts,
        8,
        "CompressionOptions::default().decoder_contexts"
    );
    let o = Options::default();
    assert_eq!(o.compression.decoder_contexts, 8, "Options::default()");
    let term = 8 * DECODER_CONTEXT_BYTES as u64;
    assert_eq!(decoder_pool_bytes(&o), term, "budget::decoder_pool_bytes");
    let fs = SimFs::new();
    let db = open_ok(&fs, &base(), "defaults");
    let u = db.memory_usage();
    assert_eq!(
        (u.decoder_pool.limit, u.decoder_pool.live),
        (term, term),
        "memory_usage().decoder_pool at the default: 8 × {DECODER_CONTEXT_BYTES} B"
    );
    db.close().expect("close");
}

// ───────────────────────────── validation ─────────────────────────────

type Set = fn(&mut Options);

/// `lo..=hi` as the message may write it: plain, or with thousands
/// separators.
fn range_forms(lo: u64, hi: u64) -> [String; 2] {
    fn sep(v: u64) -> String {
        let s = v.to_string();
        let mut out = String::new();
        for (i, c) in s.chars().enumerate() {
            if i > 0 && (s.len() - i).is_multiple_of(3) {
                out.push(',');
            }
            out.push(c);
        }
        out
    }
    [format!("{lo}..={hi}"), format!("{}..={}", sep(lo), sep(hi))]
}

/// Each out-of-range value: the field the message must name, and the
/// range forms it must contain one of.
fn bad_cases() -> Vec<(&'static str, Vec<String>, Set)> {
    let r = |lo, hi| range_forms(lo, hi).to_vec();
    let old_range = |inline: u64| {
        let mut v = range_forms(0, inline).to_vec();
        v.push("0..=inline_value_max".to_owned());
        v
    };
    vec![
        ("inline_value_max", r(0, 2_048), |o| {
            o.inline_value_max = 2_049
        }),
        ("inline_value_max", r(0, 2_048), |o| {
            o.inline_value_max = u32::MAX
        }),
        ("old_version_inline_max", old_range(512), |o| {
            o.inline_value_max = 512;
            o.old_version_inline_max = 513;
        }),
        ("old_version_inline_max", old_range(0), |o| {
            o.inline_value_max = 0;
            o.old_version_inline_max = 1;
        }),
        ("old_version_inline_max", old_range(2_048), |o| {
            o.inline_value_max = 2_048;
            o.old_version_inline_max = 2_049;
        }),
        ("key_page_share", r(0, 100), |o| o.key_page_share = 101),
        ("key_page_share", r(0, 100), |o| o.key_page_share = 255),
        ("value_layout", r(1, 16), |o| {
            o.value_layout = ValueLayout::Interleaved { max_back: 0 }
        }),
        ("value_layout", r(1, 16), |o| {
            o.value_layout = ValueLayout::Interleaved { max_back: 17 }
        }),
        ("value_layout", r(1, 16), |o| {
            o.value_layout = ValueLayout::Interleaved { max_back: 255 }
        }),
        ("interleave_get_pages", r(1, 64), |o| {
            o.interleave_get_pages = 0
        }),
        ("interleave_get_pages", r(1, 64), |o| {
            o.interleave_get_pages = 65
        }),
        ("interleave_get_pages", r(1, 64), |o| {
            o.interleave_get_pages = 255
        }),
        ("compression.min_value_bytes", r(64, 65_536), |o| {
            o.compression.min_value_bytes = 0
        }),
        ("compression.min_value_bytes", r(64, 65_536), |o| {
            o.compression.min_value_bytes = 63
        }),
        ("compression.min_value_bytes", r(64, 65_536), |o| {
            o.compression.min_value_bytes = 65_537
        }),
        ("compression.min_value_bytes", r(64, 65_536), |o| {
            o.compression.min_value_bytes = u32::MAX
        }),
        ("compression.threads", r(1, 16), |o| {
            o.compression.threads = 0
        }),
        ("compression.threads", r(1, 16), |o| {
            o.compression.threads = 17
        }),
        ("compression.threads", r(1, 16), |o| {
            o.compression.threads = 255
        }),
        ("compression.decoder_contexts", r(1, 64), |o| {
            o.compression.decoder_contexts = 0
        }),
        ("compression.decoder_contexts", r(1, 64), |o| {
            o.compression.decoder_contexts = 65
        }),
    ]
}

/// §I.6 "Validation at open": every out-of-range value is
/// `InvalidArgument` naming the field and the range; nothing is clamped.
/// Each case runs with compression off and on (validation does not depend
/// on the codec) and under both layouts where the field is not the layout.
#[test]
fn every_out_of_range_value_is_invalid_argument_naming_field_and_range() {
    let mut fails = Vec::new();
    for (i, (field, ranges, set)) in bad_cases().into_iter().enumerate() {
        for codec in [Codec::None, Codec::Simdlz] {
            let mut o = base();
            o.compression.codec = codec;
            set(&mut o);
            let what = format!("case {i} ({field}, codec {codec:?})");
            match open(&SimFs::new(), &o) {
                Err(Error::InvalidArgument(m)) => {
                    if !m.contains(field) {
                        fails.push(format!("{what}: the message does not name {field}: {m:?}"));
                    }
                    if !ranges.iter().any(|r| m.contains(r.as_str())) {
                        fails.push(format!(
                            "{what}: the message does not name the range (one of {ranges:?}): \
                             {m:?}"
                        ));
                    }
                }
                Err(e) => fails.push(format!("{what}: want InvalidArgument, got {e}")),
                Ok(db) => {
                    db.close().ok();
                    fails.push(format!("{what}: an out-of-range value opened (clamped?)"));
                }
            }
        }
    }
    assert!(
        fails.is_empty(),
        "{} refusals wrong:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// Every bound of every §I.6 field opens (and writes and reads back), and
/// the options are not clamped: the store reports what it was given
/// through what it writes (a table under each setting reads back).
#[test]
fn every_bound_of_every_field_opens() {
    let ok: Vec<(&str, Set)> = vec![
        ("inline_value_max 0", |o| o.inline_value_max = 0),
        ("inline_value_max 2048", |o| o.inline_value_max = 2_048),
        ("old_version_inline_max 0", |o| {
            o.inline_value_max = 2_048;
            o.old_version_inline_max = 0;
        }),
        ("old_version_inline_max = inline_value_max 2048", |o| {
            o.inline_value_max = 2_048;
            o.old_version_inline_max = 2_048;
        }),
        ("old_version_inline_max = inline_value_max 0", |o| {
            o.inline_value_max = 0;
            o.old_version_inline_max = 0;
        }),
        ("key_page_share 0", |o| o.key_page_share = 0),
        ("key_page_share 100", |o| o.key_page_share = 100),
        ("lean_pages true", |o| o.lean_pages = true),
        ("lean_pages false", |o| o.lean_pages = false),
        ("value_layout Runs", |o| o.value_layout = ValueLayout::Runs),
        ("value_layout max_back 1", |o| {
            o.value_layout = ValueLayout::Interleaved { max_back: 1 }
        }),
        ("value_layout max_back 16", |o| {
            o.value_layout = ValueLayout::Interleaved { max_back: 16 }
        }),
        ("interleave_get_pages 1", |o| o.interleave_get_pages = 1),
        ("interleave_get_pages 64", |o| o.interleave_get_pages = 64),
        ("codec None", |o| o.compression.codec = Codec::None),
        ("codec Simdlz", |o| o.compression.codec = Codec::Simdlz),
        ("bottommost_codec Some(None)", |o| {
            o.compression.codec = Codec::Simdlz;
            o.compression.bottommost_codec = Some(Codec::None);
        }),
        ("bottommost_codec Some(Simdlz) alone", |o| {
            o.compression.codec = Codec::None;
            o.compression.bottommost_codec = Some(Codec::Simdlz);
        }),
        ("min_value_bytes 64", |o| {
            o.compression.codec = Codec::Simdlz;
            o.compression.min_value_bytes = 64;
        }),
        ("min_value_bytes 65536", |o| {
            o.compression.codec = Codec::Simdlz;
            o.compression.min_value_bytes = 65_536;
        }),
        ("threads 1", |o| {
            o.compression.codec = Codec::Simdlz;
            o.compression.threads = 1;
        }),
        ("threads 16", |o| {
            o.compression.codec = Codec::Simdlz;
            o.compression.threads = 16;
        }),
        ("decoder_contexts 1", |o| o.compression.decoder_contexts = 1),
        ("decoder_contexts 64", |o| {
            o.compression.decoder_contexts = 64
        }),
    ];
    for (name, set) in ok {
        let mut o = base();
        set(&mut o);
        let fs = SimFs::new();
        let db = open(&fs, &o).unwrap_or_else(|e| panic!("{name}: a bound must open: {e}"));
        let mut model = Model::new();
        let mut b = WriteBatch::new();
        for i in 0..SIZES.len() as u64 {
            let v = value(i, 0);
            b.put(&key(i), &v);
            model.insert(key(i), v);
        }
        db.write(&b, true)
            .unwrap_or_else(|e| panic!("{name}: write: {e}"));
        db.flush().unwrap_or_else(|e| panic!("{name}: flush: {e}"));
        check_store(&db, &model, name);
        db.close().unwrap_or_else(|e| panic!("{name}: close: {e}"));
    }
}

// ───────────────────────────── any setting written, any setting read ─────────────────────────────

/// The six settings: each a writer setting and a reader setting.
fn settings() -> Vec<(&'static str, Options)> {
    let mut v = Vec::new();
    let mut o = base();
    o.value_layout = ValueLayout::Runs;
    v.push(("runs C512 off", o));

    let mut o = base();
    o.value_layout = ValueLayout::Interleaved { max_back: 1 };
    o.inline_value_max = 0;
    o.lean_pages = true;
    o.compression.codec = Codec::Simdlz;
    o.compression.min_value_bytes = 64;
    o.compression.threads = 1;
    v.push(("ilv1 C0 lean simdlz min64", o));

    let mut o = base();
    o.value_layout = ValueLayout::Interleaved { max_back: 4 };
    o.inline_value_max = 1_024;
    o.compression.codec = Codec::Simdlz;
    o.compression.bottommost_codec = Some(Codec::None);
    o.key_page_share = 0;
    o.interleave_get_pages = 1;
    o.compression.decoder_contexts = 1;
    v.push(("ilv4 C1024 simdlz/bottom-none gp1 dc1", o));

    let mut o = base();
    o.value_layout = ValueLayout::Interleaved { max_back: 16 };
    o.inline_value_max = 2_048;
    o.old_version_inline_max = 2_048;
    o.lean_pages = true;
    o.compression.codec = Codec::None;
    o.compression.bottommost_codec = Some(Codec::Simdlz);
    o.interleave_get_pages = 64;
    o.compression.threads = 16;
    o.compression.decoder_contexts = 64;
    v.push(("ilv16 C2048 O2048 lean bottom-simdlz gp64 t16 dc64", o));

    let mut o = base();
    o.value_layout = ValueLayout::Runs;
    o.inline_value_max = 2_048;
    o.old_version_inline_max = 1_024;
    o.compression.codec = Codec::Simdlz;
    o.compression.min_value_bytes = 65_536;
    o.key_page_share = 100;
    v.push(("runs C2048 O1024 simdlz min65536 kps100", o));

    let mut o = base();
    o.value_layout = ValueLayout::Runs;
    o.inline_value_max = 0;
    o.lean_pages = true;
    o.compression.codec = Codec::Simdlz;
    o.compression.threads = 1;
    v.push(("runs C0 lean simdlz t1", o));
    v
}

/// The store every writer setting writes: keys 0..160 and the `0xFF`
/// keys, flushed and compacted to the bottom; then a third rewritten, one
/// in ten deleted, a range deleted, flushed again (an L0 table over the
/// bottom one, old versions below).
fn write_store(fs: &SimFs, o: &Options, what: &str) -> Model {
    let db = open_ok(fs, o, what);
    let mut model = Model::new();
    let mut b = WriteBatch::new();
    for i in 0..160u64 {
        let v = value(i, 0);
        b.put(&key(i), &v);
        model.insert(key(i), v);
    }
    for (j, k) in ff_keys().into_iter().enumerate() {
        let v = value(j as u64 * 7 + 5, 0);
        b.put(&k, &v);
        model.insert(k, v);
    }
    db.write(&b, true)
        .unwrap_or_else(|e| panic!("{what}: write: {e}"));
    db.flush().unwrap_or_else(|e| panic!("{what}: flush: {e}"));
    db.compact_all()
        .unwrap_or_else(|e| panic!("{what}: compact_all: {e}"));
    let mut b = WriteBatch::new();
    for i in (0..160u64).filter(|i| i % 3 == 1) {
        let v = value(i, 1);
        b.put(&key(i), &v);
        model.insert(key(i), v);
    }
    for i in (0..160u64).filter(|i| i % 10 == 7) {
        b.delete(&key(i));
        model.remove(&key(i));
    }
    b.delete_range(&key(40), Some(&key(52)));
    model.retain(|k, _| !(k.as_slice() >= key(40).as_slice() && k.as_slice() < key(52).as_slice()));
    let v = value(3, 2);
    b.put(&[0xFF; 16], &v);
    model.insert(vec![0xFF; 16], v);
    db.write(&b, true)
        .unwrap_or_else(|e| panic!("{what}: write 2: {e}"));
    db.flush()
        .unwrap_or_else(|e| panic!("{what}: flush 2: {e}"));
    check_store(&db, &model, &format!("{what}: as written"));
    db.close().unwrap_or_else(|e| panic!("{what}: close: {e}"));
    model
}

/// §I.6 rule 2: "Readers need no writer option. Every table carries what
/// a reader needs. Any option can change between opens."
#[test]
fn a_store_written_under_one_setting_reads_under_every_other() {
    let ss = settings();
    for (wn, wo) in &ss {
        let fs = SimFs::new();
        let model = write_store(&fs, wo, &format!("written under [{wn}]"));
        for (rn, ro) in &ss {
            let what = format!("written under [{wn}], read under [{rn}]");
            let db = open_ok(&fs, ro, &what);
            check_store(&db, &model, &what);
            db.close().unwrap_or_else(|e| panic!("{what}: close: {e}"));
        }
    }
}

// ───────────────────────────── writer options switched between flushes ─────────────────────────────

fn opt1_seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_OPT1_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_OPT1_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

/// Random writer options (every writer field of §I.6 at a random in-range
/// value, bounds favoured) and random reader options.
fn random_opts(r: &mut SimRng) -> (Options, String) {
    let mut o = base();
    o.value_layout = match r.below(3) {
        0 => ValueLayout::Runs,
        1 => ValueLayout::Interleaved {
            max_back: [1u8, 4, 16][r.below(3) as usize],
        },
        _ => ValueLayout::Interleaved {
            max_back: 1 + r.below(16) as u8,
        },
    };
    o.inline_value_max = match r.below(4) {
        0 => [0u32, 1, 512, 1_024, 2_047, 2_048][r.below(6) as usize],
        _ => r.below(2_049) as u32,
    };
    o.old_version_inline_max = match r.below(3) {
        0 => 0,
        1 => o.inline_value_max,
        _ => r.below(u64::from(o.inline_value_max) + 1) as u32,
    };
    o.lean_pages = r.chance(1, 2);
    o.compression.codec = if r.chance(2, 3) {
        Codec::Simdlz
    } else {
        Codec::None
    };
    o.compression.bottommost_codec = match r.below(3) {
        0 => None,
        1 => Some(Codec::None),
        _ => Some(Codec::Simdlz),
    };
    o.compression.min_value_bytes = match r.below(3) {
        0 => [64u32, 512, 65_536][r.below(3) as usize],
        _ => 64 + r.below(65_536 - 64 + 1) as u32,
    };
    o.compression.threads = 1 + r.below(16) as u8;
    o.key_page_share = r.below(101) as u8;
    o.interleave_get_pages = 1 + r.below(64) as u8;
    o.compression.decoder_contexts = 1 + r.below(64) as u8;
    let d = format!(
        "{:?} C{} O{} lean {} codec {:?} bottom {:?} min {} threads {} kps {} gp {} dc {}",
        o.value_layout,
        o.inline_value_max,
        o.old_version_inline_max,
        o.lean_pages,
        o.compression.codec,
        o.compression.bottommost_codec,
        o.compression.min_value_bytes,
        o.compression.threads,
        o.key_page_share,
        o.interleave_get_pages,
        o.compression.decoder_contexts
    );
    (o, d)
}

/// §I.8 OPT1: "switching each writer option between flushes yields a
/// store that verifies clean and equals the model".
#[test]
fn writer_options_switched_between_flushes_keep_the_model() {
    for seed in opt1_seeds(3) {
        let r = std::panic::catch_unwind(|| switched_run(seed));
        if let Err(p) = r {
            let m = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_default();
            panic!("seed {seed} failed (replay with GLUON_OPT1_SEED={seed}): {m}");
        }
    }
}

fn switched_run(seed: u64) {
    let mut r = SimRng::new(0x0F71_5EED ^ seed);
    let fs = SimFs::new();
    let mut model = Model::new();
    let mut round = 10u64;
    for step in 0..8 {
        let (o, d) = random_opts(&mut r);
        let what = format!("seed {seed} step {step} [{d}]");
        let db = open_ok(&fs, &o, &what);
        let mut b = WriteBatch::new();
        let mut bytes = 0usize;
        for _ in 0..40 {
            let i = r.below(200);
            match r.below(10) {
                0 => {
                    b.delete(&key(i));
                    model.remove(&key(i));
                }
                1 => {
                    let j = i + 1 + r.below(8);
                    b.delete_range(&key(i), Some(&key(j)));
                    model.retain(|k, _| {
                        !(k.as_slice() >= key(i).as_slice() && k.as_slice() < key(j).as_slice())
                    });
                }
                2 => {
                    let k = ff_keys()[r.below(3) as usize].clone();
                    let v = value(i, round);
                    bytes += v.len();
                    b.put(&k, &v);
                    model.insert(k, v);
                }
                _ => {
                    let v = value(i * 7 + r.below(7), round);
                    bytes += v.len();
                    b.put(&key(i), &v);
                    model.insert(key(i), v);
                }
            }
            round += 1;
            if bytes > 1 << 20 {
                db.write(&b, true)
                    .unwrap_or_else(|e| panic!("{what}: write: {e}"));
                b = WriteBatch::new();
                bytes = 0;
            }
        }
        if !b.is_empty() {
            db.write(&b, true)
                .unwrap_or_else(|e| panic!("{what}: write: {e}"));
        }
        db.flush().unwrap_or_else(|e| panic!("{what}: flush: {e}"));
        match r.below(4) {
            0 => db
                .compact_all()
                .unwrap_or_else(|e| panic!("{what}: compact_all: {e}")),
            1 => db
                .compact()
                .unwrap_or_else(|e| panic!("{what}: compact: {e}")),
            _ => {}
        }
        check_store(&db, &model, &what);
        db.close().unwrap_or_else(|e| panic!("{what}: close: {e}"));
    }
    // A final read under the defaults.
    let what = format!("seed {seed}: reopened at the defaults");
    let db = open_ok(&fs, &base(), &what);
    check_store(&db, &model, &what);
    db.close().unwrap_or_else(|e| panic!("{what}: close: {e}"));
}

// ───────────────────────────── no POC switch, no region names ─────────────────────────────

fn rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let mut es: Vec<_> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("read_dir {}: {e}", dir.display()))
        .map(|e| e.expect("dir entry").path())
        .collect();
    es.sort();
    for p in es {
        if p.is_dir() {
            rs_files(&p, out);
        } else if p.extension().is_some_and(|x| x == "rs") {
            out.push(p);
        }
    }
}

fn storage_src() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src")
}

fn crates_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .to_path_buf()
}

fn is_word(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// Whether `line` holds `name` as a whole identifier (not inside a longer
/// one): `DEFAULT_ILV_GET_PAGES` does not hold `ILV_GET_PAGES`.
fn holds_ident(line: &str, name: &str) -> bool {
    let b = line.as_bytes();
    let mut from = 0;
    while let Some(at) = line[from..].find(name) {
        let s = from + at;
        let e = s + name.len();
        let before = s == 0 || !is_word(b[s - 1]);
        let after = e >= b.len() || !is_word(b[e]);
        if before && after {
            return true;
        }
        from = s + 1;
    }
    false
}

/// Whether `line` holds an identifier that starts with `prefix`
/// (case-insensitive), e.g. `poc_`.
fn holds_prefix(line: &str, prefix: &str) -> bool {
    let low = line.to_ascii_lowercase();
    let b = low.as_bytes();
    let mut from = 0;
    while let Some(at) = low[from..].find(prefix) {
        let s = from + at;
        if s == 0 || !is_word(b[s - 1]) {
            return true;
        }
        from = s + 1;
    }
    false
}

/// The code lines of a source file (comments after `//` dropped), each
/// with whether it is test code: a file named `tests.rs` or `*_tests.rs`,
/// or every line from a `#[cfg(test)]` that a `mod` item follows.
fn code_lines(p: &Path) -> Vec<(usize, String, bool)> {
    let text = std::fs::read_to_string(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
    let name = p.file_name().unwrap().to_string_lossy().into_owned();
    let mut test = name == "tests.rs" || name.ends_with("_tests.rs");
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        let t = l.trim_start();
        if t.starts_with("#[cfg(test)]")
            && lines
                .get(i + 1)
                .is_some_and(|n| n.trim_start().starts_with("mod ") || n.contains(" mod "))
        {
            test = true;
        }
        let code = match l.find("//") {
            Some(c) => &l[..c],
            None => l,
        };
        out.push((i + 1, code.to_owned(), test));
    }
    out
}

/// R15 (§I.6): "The POC's statics (`ILV_MAX_BACK`, `ILV_GET_PAGES`,
/// `LEAN`, `HOOK`, the reader gate, the `GLUON_POC_*` environment reads,
/// the bench's `PACK_MIN`) do not survive; a grep test over
/// `gluon-storage/src` pins it."
#[test]
fn no_poc_switch_decides_a_layout_in_gluon_storage_src() {
    let mut files = Vec::new();
    rs_files(&storage_src(), &mut files);
    assert!(files.len() > 20, "found the sources: {}", files.len());
    let poc_idents = ["ILV_MAX_BACK", "ILV_GET_PAGES", "PACK_MIN", "READER_GATE"];
    // Words that name a layout decision: a `static` named with one is a
    // process-wide layout switch.
    let layout_words = [
        "LEAN",
        "HOOK",
        "LAYOUT",
        "MAX_BACK",
        "GET_PAGES",
        "PACK_MIN",
        "INLINE",
        "REGION",
        "GATE",
        "POC",
    ];
    // Process-wide mutable statics that decide no layout, with why.
    let allowed_statics = [
        ("pipeline/point.rs", "NEXT_POOL_SHARD"), // a reader's spare-pool shard
        ("pipeline/point.rs", "BURST_CAP"),       // P2's prefetch cap: no byte
        ("table.rs", "PREFETCH"),                 // prefetch on/off: no byte
        ("compress.rs", "ENCODE_WORKERS"),        // a count of running threads
        ("table2.rs", "NO_FENCE"),                // an immutable empty index
        ("fs/sim.rs", "FIRINGS"),                 // the simulator's fault counters
        ("fs/gate.rs", "NEXT_SLOT"),              // the I/O gate's slot numbers
    ];
    let allowed_env = [
        ("table.rs", "GLUON_PREFETCH"),
        ("pipeline/point.rs", "GLUON_BURST_CAP"),
    ];
    let root = storage_src();
    let mut fails = Vec::new();
    for p in &files {
        let rel = p
            .strip_prefix(&root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/");
        for (n, line, test) in code_lines(p) {
            let at = format!("src/{rel}:{n}: {}", line.trim());
            if line.contains("GLUON_POC") {
                fails.push(format!("{at}: a GLUON_POC name"));
            }
            if holds_prefix(&line, "poc_") {
                fails.push(format!("{at}: a poc_ name"));
            }
            for id in poc_idents {
                if holds_ident(&line, id) {
                    fails.push(format!("{at}: the POC's {id}"));
                }
            }
            if let Some(s) = line.find("static ")
                && (s == 0 || !is_word(line.as_bytes()[s - 1]))
            {
                let rest = line[s + 7..].trim_start();
                let rest = rest.strip_prefix("mut ").unwrap_or(rest);
                let name: String = rest
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() && !name.starts_with('\'') {
                    if let Some(w) = layout_words.iter().find(|w| name.contains(*w)) {
                        fails.push(format!("{at}: a static named with {w:?}"));
                    }
                    let process_wide = line.contains("static mut")
                        || [
                            "Atomic", "Mutex", "RwLock", "LazyLock", "OnceLock", "OnceCell",
                        ]
                        .iter()
                        .any(|t| line.contains(t));
                    if process_wide
                        && !test
                        && !allowed_statics.iter().any(|(f, s)| *f == rel && *s == name)
                    {
                        fails.push(format!(
                            "{at}: a process-wide mutable static {name} outside the allowlist"
                        ));
                    }
                }
            }
            for read in ["env::var(", "env::var_os(", "option_env!(", "env::vars("] {
                if line.contains(read) && !test {
                    let ok = allowed_env
                        .iter()
                        .any(|(f, v)| *f == rel && line.contains(v));
                    if !ok {
                        fails.push(format!("{at}: an environment read outside test code"));
                    }
                }
            }
        }
    }
    assert!(
        fails.is_empty(),
        "{} POC switches or unlisted process-wide switches in gluon-storage/src:\n{}",
        fails.len(),
        fails.join("\n")
    );
}

/// §I.6: "The region knobs are dropped: `value_region`,
/// `value_region_pending_pages`, `region_fill` (all seven fields) and
/// `IterOptions::region_fill`." No `.rs` file under `crates/` names them.
#[test]
fn no_region_knob_name_exists() {
    // Built from parts, though this file is left out below.
    let names = [["value", "_region"].concat(), ["region", "_fill"].concat()];
    let mut files = Vec::new();
    rs_files(&crates_dir(), &mut files);
    assert!(
        files.len() > 100,
        "found the crates' sources: {}",
        files.len()
    );
    let mut fails = Vec::new();
    // This file quotes the names in its docs (§I.6's sentence): it is the
    // one file left out.
    for p in files
        .iter()
        .filter(|p| !p.ends_with("gluon-storage/tests/options_ilv.rs"))
    {
        let text = std::fs::read_to_string(p).unwrap_or_default();
        for (n, l) in text.lines().enumerate() {
            for name in &names {
                if l.contains(name.as_str()) {
                    fails.push(format!("{}:{}: {}", p.display(), n + 1, l.trim()));
                }
            }
        }
    }
    assert!(
        fails.is_empty(),
        "{} lines name a region knob:\n{}",
        fails.len(),
        fails.join("\n")
    );
}
