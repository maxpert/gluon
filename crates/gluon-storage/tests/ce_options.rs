//! Slice CE, C9a (design 06 §I.6, §11.1, §4.7): `Options::compression`,
//! the reserve's encode terms and the minimum-budget fallback.
//!
//! - **`CompressionOptions::off()`:** both codecs `None`, the other fields
//!   the documented defaults (`min_value_bytes` 512, `threads` 2,
//!   `decoder_contexts` CC's). `options_defaults.rs` has the defaults.
//! - **Validation at open:** `min_value_bytes` outside `64..=65,536` and
//!   `threads` outside `1..=16` are `InvalidArgument` naming the field and
//!   its range; each bound itself opens. Nothing is clamped.
//! - **The reserve (§4.7):** "compression on" is `codec ≠ None` or
//!   `bottommost_codec = Some(Simdlz)`. Off, the terms are today's to the
//!   byte; on, the flush and the compaction terms each grow by at least
//!   the §4.7 rows that are measured or fixed: the prefix buffer (4 MiB +
//!   256 KiB), the `EncoderDict` (131,135 B), the trainer's peak (591 KB,
//!   counted as 591,000 B), and per encode thread a `ValueEncoder`'s
//!   `memory_bytes()` (its `Compressor` and verify context). The
//!   compaction term grows by at least the flush term's growth (it adds
//!   the input decoders, §4.7's last row). The terms grow with `threads`
//!   and depend on the options alone, never on `memory_budget`.
//! - **The minimum-budget fallback (§4.7 steps 1-3):** at the budget that
//!   holds the full reserve exactly, `WriteMode::Dictionaries` and the
//!   background limit is `background_reserve`; one byte less,
//!   `NoDictionary`, the limit is the no-dictionary terms' sum, and a
//!   flush of 6 MiB of compressible values writes a packed table with no
//!   dictionary; one byte under the no-dictionary need, `InvalidArgument`
//!   naming the budget needed. The mode is not sticky: a reopen with the
//!   full budget trains again. Both codecs `None`: `WriteMode::Off`.
//!
//! The exact encode terms are the implementer's (§4.7 sizes the window
//! and the input decoders by model only); these tests pin the measured
//! lower bounds and the structure, and `memory_budget_reserve.rs`
//! measures compressed jobs against the terms.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ce_options`.

mod audit_util;
mod cc_util;
mod cd_util;
mod ce_util;
mod verify_util;

use gluon_storage::budget::{
    background_reserve, decoder_pool_bytes, reserve_terms, reserve_terms_no_dictionary,
};
use gluon_storage::compress::{
    Codec, CompressionOptions, DEFAULT_DECODER_CONTEXTS, ValueEncoder, WriteMode,
};
use gluon_storage::db::ValueLayout;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Error, Options};

use ce_util::*;

/// §4.7: the prefix buffer, one output at a time.
const PREFIX: u64 = (4 << 20) + (256 << 10);
/// §4.7: the `EncoderDict` (measured, plan §1).
const ENC_DICT: u64 = 131_135;
/// §4.7: the trainer's peak (591 KB measured, `pocmem`), at its smaller
/// reading.
const TRAINER: u64 = 591_000;
const MIB: u64 = 1 << 20;

fn enc_ctx() -> u64 {
    ValueEncoder::new().expect("encoder").memory_bytes() as u64
}

#[test]
fn off_has_no_codec_and_the_documented_numbers() {
    let c = CompressionOptions::off();
    assert_eq!(c.codec, Codec::None, "codec");
    assert_eq!(c.bottommost_codec, None, "bottommost_codec (None = codec)");
    assert_eq!(c.min_value_bytes, 512, "min_value_bytes");
    assert_eq!(c.threads, 2, "threads");
    assert_eq!(
        c.decoder_contexts, DEFAULT_DECODER_CONTEXTS,
        "decoder_contexts"
    );
    assert_eq!(Options::legacy_runs().compression, c, "legacy_runs()");
}

fn open_with(f: impl FnOnce(&mut Options)) -> gluon_storage::Result<Db> {
    let mut o = cc_util::opts(ValueLayout::Runs);
    o.compression.codec = Codec::Simdlz;
    f(&mut o);
    let fs = SimFs::new();
    Db::open(verify_util::arc(&fs), verify_util::dir(), o)
}

/// §I.6 "Validation at open": every out-of-range value is
/// `InvalidArgument` naming the field and the range; nothing is clamped.
#[test]
fn out_of_range_writer_options_are_rejected_naming_the_field() {
    type Set = fn(&mut Options);
    let bad: [(&str, Set); 5] = [
        ("compression.min_value_bytes", |o| {
            o.compression.min_value_bytes = 63
        }),
        ("compression.min_value_bytes", |o| {
            o.compression.min_value_bytes = 65_537
        }),
        ("compression.min_value_bytes", |o| {
            o.compression.min_value_bytes = 0
        }),
        ("compression.threads", |o| o.compression.threads = 0),
        ("compression.threads", |o| o.compression.threads = 17),
    ];
    for (i, (field, set)) in bad.iter().enumerate() {
        match open_with(*set) {
            Err(Error::InvalidArgument(m)) => assert!(
                m.contains(field),
                "case {i}: the refusal must name {field}: {m:?}"
            ),
            Err(e) => panic!("case {i} ({field}): want InvalidArgument, got {e}"),
            Ok(db) => {
                db.close().ok();
                panic!("case {i} ({field}): an out-of-range value opened (clamped?)");
            }
        }
    }
    // The same fields are rejected with compression off too: validation
    // does not depend on the codec.
    match open_with(|o| {
        o.compression.codec = Codec::None;
        o.compression.threads = 0;
    }) {
        Err(Error::InvalidArgument(m)) => assert!(m.contains("compression.threads"), "{m:?}"),
        other => panic!(
            "threads 0 with codec None: want InvalidArgument, got {:?}",
            other.err()
        ),
    }
}

#[test]
fn every_bound_of_the_writer_options_opens() {
    type Set = fn(&mut Options);
    let ok: [(&str, Set); 6] = [
        ("min 64", |o| o.compression.min_value_bytes = 64),
        ("min 65536", |o| o.compression.min_value_bytes = 65_536),
        ("threads 1", |o| o.compression.threads = 1),
        ("threads 16", |o| o.compression.threads = 16),
        ("bottommost only", |o| {
            o.compression.codec = Codec::None;
            o.compression.bottommost_codec = Some(Codec::Simdlz);
        }),
        ("bottommost none", |o| {
            o.compression.bottommost_codec = Some(Codec::None)
        }),
    ];
    for (name, set) in ok {
        let mut o = cc_util::opts(ValueLayout::Runs);
        o.compression.codec = Codec::Simdlz;
        set(&mut o);
        fit_budget(&mut o);
        let fs = SimFs::new();
        let db = Db::open(verify_util::arc(&fs), verify_util::dir(), o)
            .unwrap_or_else(|e| panic!("{name}: a value in range must open: {e}"));
        db.close().unwrap();
    }
}

/// Raises `o.memory_budget` so the shares fit.
fn fit_budget(o: &mut Options) {
    let need = need(o, background_reserve(o));
    if o.memory_budget < need {
        o.memory_budget = need;
    }
}

/// The budget the shares need with a background share of `background`
/// (`budget::Limits::of`): memtables + block cache + background + decoder
/// pool + the 16 MiB metadata floor.
fn need(o: &Options, background: u64) -> u64 {
    (o.memtable_bytes as u64) * (o.max_imms as u64 + 1)
        + o.block_cache_bytes
        + background
        + decoder_pool_bytes(o)
        + gluon_storage::budget::MIN_METADATA_BYTES
}

fn with(f: impl FnOnce(&mut Options)) -> Options {
    let mut o = Options::legacy_runs();
    f(&mut o);
    o
}

/// §4.7: off, today's terms to the byte (14,555,312 B at the defaults);
/// on, each term grows by at least the measured rows.
#[test]
fn compression_on_adds_the_encode_terms_to_both_jobs() {
    let off = Options::legacy_runs();
    let (f0, c0) = reserve_terms(&off);
    assert_eq!(
        f0 + c0,
        14_555_312,
        "the reserve at the defaults (compression off)"
    );
    let ctx = enc_ctx();
    eprintln!("ValueEncoder::memory_bytes() = {ctx} B");
    for (name, o) in [
        (
            "codec simdlz",
            with(|o| o.compression.codec = Codec::Simdlz),
        ),
        (
            "bottommost only",
            with(|o| o.compression.bottommost_codec = Some(Codec::Simdlz)),
        ),
        (
            "codec simdlz, bottommost none",
            with(|o| {
                o.compression.codec = Codec::Simdlz;
                o.compression.bottommost_codec = Some(Codec::None);
            }),
        ),
    ] {
        let (f, c) = reserve_terms(&o);
        let (df, dc) = (f.saturating_sub(f0), c.saturating_sub(c0));
        let floor = PREFIX + ENC_DICT + TRAINER + u64::from(o.compression.threads) * ctx;
        eprintln!("{name}: flush +{df} B, compaction +{dc} B (floor {floor} B)");
        assert!(
            df >= floor,
            "{name}: the flush term grew by {df} B, under the §4.7 rows ({floor} B)"
        );
        assert!(
            dc >= df,
            "{name}: the compaction term grew by {dc} B, less than the flush's {df} B \
             (it also holds the input decoders)"
        );
        assert_eq!(
            background_reserve(&o),
            f + c,
            "{name}: the reserve is the sum"
        );
    }
    // `bottommost_codec: Some(None)` with `codec: None` is off.
    let both_off = with(|o| o.compression.bottommost_codec = Some(Codec::None));
    assert_eq!(
        reserve_terms(&both_off),
        (f0, c0),
        "both codecs None is off"
    );
}

#[test]
fn the_encode_terms_grow_with_threads_and_not_with_the_budget() {
    let ctx = enc_ctx();
    let at = |threads: u8, budget: u64| {
        reserve_terms(&with(|o| {
            o.compression.codec = Codec::Simdlz;
            o.compression.threads = threads;
            o.memory_budget = budget;
        }))
    };
    let (f2, c2) = at(2, 1 << 30);
    let (f4, c4) = at(4, 1 << 30);
    assert!(
        f4 >= f2 + 2 * ctx && c4 >= c2 + 2 * ctx,
        "two more encode threads add at least two contexts ({ctx} B each) to each term: \
         flush {f2} → {f4}, compaction {c2} → {c4}"
    );
    assert_eq!(
        at(2, 8 << 30),
        (f2, c2),
        "the terms do not depend on memory_budget"
    );
    let (f1, _) = at(1, 1 << 30);
    assert!(f1 < f2, "threads 1: a smaller term ({f1} B against {f2} B)");
}

/// §4.7 step 2: the no-dictionary terms drop exactly the dictionary rows
/// (at least the prefix, the `EncoderDict` and the trainer), keep the
/// encode contexts, and equal today's terms with compression off.
#[test]
fn the_no_dictionary_terms_drop_the_dictionary_rows() {
    let off = Options::legacy_runs();
    assert_eq!(
        reserve_terms_no_dictionary(&off),
        reserve_terms(&off),
        "compression off: no dictionary term to drop"
    );
    let on = with(|o| o.compression.codec = Codec::Simdlz);
    let (f, c) = reserve_terms(&on);
    let (nf, nc) = reserve_terms_no_dictionary(&on);
    let (f0, c0) = reserve_terms(&off);
    let drop_rows = PREFIX + ENC_DICT + TRAINER;
    assert!(
        f - nf >= drop_rows && c - nc >= drop_rows,
        "no-dictionary mode drops at least the dictionary rows ({drop_rows} B) from each \
         term: flush {f} → {nf}, compaction {c} → {nc}"
    );
    let ctx = enc_ctx() * u64::from(on.compression.threads);
    assert!(
        nf >= f0 + ctx && nc >= c0 + ctx,
        "no-dictionary mode still encodes: its terms keep the encode contexts ({ctx} B): \
         flush {nf} (off {f0}), compaction {nc} (off {c0})"
    );
}

/// The fallback store: 300 MiB of block cache so every need is above the
/// 256 MiB minimum budget.
fn fallback_opts() -> Options {
    let mut o = on(ValueLayout::Runs);
    o.block_cache_bytes = 300 * MIB;
    o
}

/// 6 MiB of compressible values above 512 B: enough for a dictionary.
fn big_pairs() -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut r = SimRng::new(0xCE_0A01);
    (0..3_000)
        .map(|i| {
            let n = 1_500 + r.below(1_000) as usize;
            (key(i), text(&mut r, n))
        })
        .collect()
}

/// §4.7 "The minimum-budget fallback is deterministic": the mode at open,
/// from the options alone; reported; not sticky.
#[test]
fn the_minimum_budget_fallback_picks_the_mode_at_open() {
    let base = fallback_opts();
    let full = need(&base, background_reserve(&base));
    let (nf, nc) = reserve_terms_no_dictionary(&base);
    let lean = need(&base, nf + nc);
    assert!(
        lean < full,
        "fixture: the no-dictionary need {lean} B is under the full {full} B"
    );
    let fs = SimFs::new();

    // Step 1: the full reserve fits.
    let mut o = base.clone();
    o.memory_budget = full;
    let db = open(&fs, &o, "full budget");
    assert_eq!(
        db.compression_mode(),
        WriteMode::Dictionaries,
        "full budget"
    );
    assert_eq!(
        db.memory_usage().background.limit,
        background_reserve(&o),
        "full budget: the background share"
    );
    db.close().unwrap();

    // Step 2: one byte less: no-dictionary mode.
    let mut o = base.clone();
    o.memory_budget = full - 1;
    let db = open(&fs, &o, "budget one under full");
    assert_eq!(
        db.compression_mode(),
        WriteMode::NoDictionary,
        "one under full"
    );
    assert_eq!(
        db.memory_usage().background.limit,
        nf + nc,
        "no-dictionary mode: the background share is the no-dictionary terms"
    );
    put_all(&db, &big_pairs(), "no-dictionary");
    db.flush().expect("flush");
    db.close().unwrap();
    let ts = tables(&fs);
    let l0: Vec<_> = ts.iter().filter(|t| t.level == 0).collect();
    assert_eq!(l0.len(), 1, "one flushed table: {}", describe(&ts));
    assert!(
        is_packed(l0[0]) && l0[0].footer.codec.dicts.is_empty(),
        "no-dictionary mode: a packed table with dict_count 0: {}",
        describe(&ts)
    );

    // Not sticky: the full budget trains again.
    let mut o = base.clone();
    o.memory_budget = full;
    let db = open(&fs, &o, "full budget again");
    assert_eq!(
        db.compression_mode(),
        WriteMode::Dictionaries,
        "reopen at full"
    );
    let more: Vec<_> = big_pairs()
        .into_iter()
        .map(|(k, v)| ([b"z".as_slice(), &k].concat(), v))
        .collect();
    put_all(&db, &more, "full again");
    db.flush().expect("flush");
    db.close().unwrap();
    let ts = tables(&fs);
    assert!(
        ts.iter()
            .any(|t| t.level == 0 && is_packed(t) && t.footer.codec.dicts.len() == 1),
        "a full-budget flush of 6 MiB of compressible values keeps a dictionary: {}",
        describe(&ts)
    );

    // Step 3: under the no-dictionary need: refused, naming the need.
    let mut o = base.clone();
    o.memory_budget = lean - 1;
    match Db::open(verify_util::arc(&SimFs::new()), verify_util::dir(), o) {
        Err(Error::InvalidArgument(m)) => assert!(
            m.contains(&lean.to_string()),
            "the refusal must name the budget needed ({lean} B): {m:?}"
        ),
        Err(e) => panic!("one under the no-dictionary need: want InvalidArgument, got {e}"),
        Ok(_) => panic!("one under the no-dictionary need opened"),
    }

    // Off: no writer encodes.
    let mut o = base.clone();
    o.compression.codec = Codec::None;
    fit_budget(&mut o);
    let db = open(&SimFs::new(), &o, "off");
    assert_eq!(db.compression_mode(), WriteMode::Off, "both codecs None");
    db.close().unwrap();
}
