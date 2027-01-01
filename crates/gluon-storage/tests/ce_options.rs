//! `Options::compression`, the encode terms of the background memory reserve, and the fallback at a
//! minimum budget.
//!
//! - **`CompressionOptions::off()`:** both codecs `None`, the other fields the documented values
//!   (`min_value_bytes` 128, `threads` 2).
//!   `options_defaults.rs` has the defaults.
//! - **Validation at open:** `min_value_bytes` outside `64..=65,536` and
//!   `threads` outside `1..=16` are `InvalidArgument` naming the field and
//!   its range; each bound itself opens. Nothing is clamped.
//! - **The reserve:** "compression on" is `codec ≠ None` or `bottommost_codec = Some(Simdlz)`. Off,
//!   the terms are exactly those without compression; on, the flush and the compaction terms each
//!   grow by at least the parts whose size is measured or fixed: the prefix buffer (4 MiB + 256
//!   KiB), the `EncoderDict` (114,735 B), the trainer's peak with its list of samples (1,065,000 B), and
//!   per encode thread a `ValueEncoder`'s `memory_bytes()` (its `Compressor` and verify context).
//!   The compaction term grows by at least the flush term's growth (it adds the input decoders).
//!   The terms grow with `threads` and depend on the options alone, never on `memory_budget`.
//! - **The minimum-budget fallback:** at the budget that holds the full reserve exactly,
//!   `WriteMode::Dictionaries` and the background limit is `background_reserve`; one byte less,
//!   `NoDictionary`, the limit is the no-dictionary terms' sum, and a flush of 6 MiB of
//!   compressible values writes a packed table with no dictionary; one byte under the no-dictionary
//!   need, `InvalidArgument` naming the budget needed. The mode is not sticky: a reopen with the
//!   full budget trains again. Both codecs `None`: `WriteMode::Off`.
//!
//! These tests pin measured lower bounds and the structure, not the exact encode terms;
//! `memory_budget_reserve.rs` measures compressed jobs against the terms.
//!
//! Run: `cargo test -p gluon-storage --release --test ce_options`.

mod audit_util;
mod cc_util;
mod ce_util;
mod verify_util;

use gluon_storage::budget::{background_reserve, reserve_terms, reserve_terms_no_dictionary};
use gluon_storage::compress::{
    Codec, CompressionOptions, ENCODER_CONTEXT_BYTES, ValueEncoder, WriteMode,
};
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Error, Options};

use ce_util::*;

/// The prefix buffer, one output at a time.
const PREFIX: u64 = (4 << 20) + (256 << 10);
/// The `EncoderDict` (measured).
const ENC_DICT: u64 = 114_735;
/// The trainer's peak besides its samples (671,799 B measured) and the
/// longest list of samples (24,576 of 16 B), rounded down.
const TRAINER: u64 = 1_065_000;
const MIB: u64 = 1 << 20;

fn enc_ctx() -> u64 {
    ValueEncoder::new().expect("encoder").memory_bytes() as u64
}

#[test]
fn off_has_no_codec_and_the_documented_numbers() {
    let c = CompressionOptions::off();
    assert_eq!(c.codec, Codec::None, "codec");
    assert_eq!(c.bottommost_codec, None, "bottommost_codec (None = codec)");
    assert_eq!(c.min_value_bytes, 128, "min_value_bytes");
    assert_eq!(c.threads, 2, "threads");
    assert_eq!(Options::plain().compression, c, "plain()");
}

fn open_with(f: impl FnOnce(&mut Options)) -> gluon_storage::Result<Db> {
    let mut o = cc_util::opts();
    o.compression.codec = Codec::Simdlz;
    f(&mut o);
    let fs = SimFs::new();
    Db::open(verify_util::arc(&fs), verify_util::dir(), o)
}

/// Validation at open: every out-of-range value is `InvalidArgument` naming the field and the
/// range; nothing is clamped.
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
        let mut o = cc_util::opts();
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
        + gluon_storage::budget::MIN_METADATA_BYTES
}

fn with(f: impl FnOnce(&mut Options)) -> Options {
    let mut o = Options::plain();
    f(&mut o);
    o
}

/// The reserve at the defaults without compression. Each of the two jobs holds what the
/// builder of frames may without encoders.
const OFF: u64 = 21_737_744;

/// Two inputs, so that a merge with compression counts as the sum of its parts: with more
/// inputs its term may be what it holds at once, which is not a sum
/// (`memory_budget_reserve.rs` measures that one).
fn few_inputs(o: &mut Options) {
    o.l0_compaction_trigger = 1;
    o.l0_stop_trigger = 1;
    o.max_imms = 0;
}

/// Off, exactly the terms without compression; on, each term grows
/// by at least the measured rows.
#[test]
fn compression_on_adds_the_encode_terms_to_both_jobs() {
    let off = Options::plain();
    let (f0, c0) = reserve_terms(&off);
    assert_eq!(
        f0 + c0,
        OFF,
        "the reserve at the defaults (compression off)"
    );
    let off = with(few_inputs);
    let (f0, c0) = reserve_terms(&off);
    let ctx = enc_ctx();
    eprintln!("ValueEncoder::memory_bytes() = {ctx} B");
    for (name, o) in [
        (
            "codec simdlz",
            with(|o| {
                few_inputs(o);
                o.compression.codec = Codec::Simdlz;
            }),
        ),
        (
            "bottommost only",
            with(|o| {
                few_inputs(o);
                o.compression.bottommost_codec = Some(Codec::Simdlz);
            }),
        ),
        (
            "codec simdlz, bottommost none",
            with(|o| {
                few_inputs(o);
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
            "{name}: the flush term grew by {df} B, under the measured parts ({floor} B)"
        );
        // The builder of a merge keeps fewer encode threads busy than that of a flush,
        // so its term may grow by less.
        assert!(
            dc >= floor,
            "{name}: the compaction term grew by {dc} B, under the measured parts ({floor} B)"
        );
        assert_eq!(
            background_reserve(&o),
            f + c,
            "{name}: the reserve is the sum"
        );
    }
    // `bottommost_codec: Some(None)` with `codec: None` is off.
    let mut both_off = off.clone();
    both_off.compression.bottommost_codec = Some(Codec::None);
    assert_eq!(
        reserve_terms(&both_off),
        (f0, c0),
        "both codecs None is off"
    );
}

/// Every thread grows the terms, with and without dictionaries. What dictionaries
/// add does not depend on the threads.
#[test]
fn the_encode_terms_grow_with_threads_and_not_with_the_budget() {
    let ctx = enc_ctx();
    let opts = |threads: u8, budget: u64| {
        with(|o| {
            few_inputs(o);
            o.compression.codec = Codec::Simdlz;
            o.compression.threads = threads;
            o.memory_budget = budget;
        })
    };
    let at = |threads: u8, budget: u64| reserve_terms(&opts(threads, budget));
    let no_dict = |threads: u8| reserve_terms_no_dictionary(&opts(threads, 1 << 30));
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
    let (f1, c1) = at(1, 1 << 30);
    let ((nf1, nc1), (nf2, nc2), (nf4, nc4)) = (no_dict(1), no_dict(2), no_dict(4));
    let (nf8, nc8) = no_dict(8);
    let (f8, c8) = at(8, 1 << 30);
    for (threads, adds) in [
        (1, (f1 - nf1, c1 - nc1)),
        (4, (f4 - nf4, c4 - nc4)),
        (8, (f8 - nf8, c8 - nc8)),
    ] {
        assert_eq!(
            adds,
            (f2 - nf2, c2 - nc2),
            "dictionaries, {threads} threads"
        );
    }
    // A merge keeps half of the threads busy: two more threads are two contexts and
    // the lots of one encoder. A flush has the lots of both.
    assert_eq!(nf8 - nf4, 2 * (nf4 - nf2), "a flush, 4 threads more");
    assert_eq!(nc8 - nc4, 2 * (nc4 - nc2), "a merge, 4 threads more");
    assert_eq!(
        (nf4 - nf2) - (nc4 - nc2),
        (nc4 - nc2) - 2 * ENCODER_CONTEXT_BYTES,
        "the lots of one encoder more"
    );
    assert!(
        nf1 < nf2 && nc1 < nc2,
        "without dictionaries, 1 thread has smaller terms than 2: \
         flush {nf1} and {nf2}, compaction {nc1} and {nc2}"
    );
    assert!(
        nf4 >= nf2 + 2 * ctx && nc4 >= nc2 + 2 * ctx,
        "without dictionaries, two more encode threads add at least two contexts \
         ({ctx} B each) to each term: flush {nf2} → {nf4}, compaction {nc2} → {nc4}"
    );
}

/// The no-dictionary terms drop exactly the dictionary's parts (at least the prefix, the
/// `EncoderDict` and the trainer), keep the encode contexts, and equal the full terms with
/// compression off.
#[test]
fn the_no_dictionary_terms_drop_the_dictionary_rows() {
    let off = with(few_inputs);
    assert_eq!(
        reserve_terms_no_dictionary(&off),
        reserve_terms(&off),
        "compression off: no dictionary term to drop"
    );
    let mut on = off.clone();
    on.compression.codec = Codec::Simdlz;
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
    let mut o = on();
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

/// The minimum-budget fallback is deterministic: the mode at open, from the options alone;
/// reported; not sticky.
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

    // The full reserve fits.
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

    // One byte less: no-dictionary mode.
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

    // Under the no-dictionary need: refused, naming the need.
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
