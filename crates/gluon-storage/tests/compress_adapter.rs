//! The adapter `gluon_storage::compress`, the only module of Gluon that names `simdlz`.
//!
//! | Clause | Tests |
//! |---|---|
//! | `Codec` 0 / 5; 1 to 4 reserved | `codec_ids` |
//! | `GLUON_SIMD` → `Isa` | `isa_mapping` |
//! | Round trip through `pack` and a decode by simdlz at 513..65,536 B, with and without a dictionary (slot 0 is `Dict::new(&[])`) | `roundtrip_513_to_65536_with_and_without_dictionary`, `roundtrip_ff_and_zero_values`, `pack_matches_model_differential` |
//! | `pack`'s bytes: varint(`raw_len`) then one simdlz block | `pack_matches_model_differential`, `golden_pack_bytes` |
//! | `min_value_bytes` is an argument | `min_value_bytes_is_an_argument`, `train_min_value_bytes_is_an_argument` |
//! | `out` is appended to, never cleared, and truncated back on Raw | `pack_appends_and_truncates_back_on_raw` |
//! | An incompressible value returns Raw | `incompressible_value_is_raw` |
//! | Stored lengths on both sides of the 12.5% cutoff | `gate_cutoff_both_sides` |
//! | Identical bytes across levels and contexts | `identical_bytes_across_levels_and_contexts` |
//! | `train()` wraps `train_encoder_dictionary` on the candidates, 24,576 at most; small tables get none | `train_wraps_trainer_on_candidates`, `train_takes_at_most_24576_samples`, `train_small_table_threshold` |
//! | `dict_id` = XXH3-64(`SEED_FILE`) of the bytes | `dictionary_types` |
//! | Keep rule: keeps on compressible, drops on random; "more than twice its length" | `keep_rule_compressible_and_random`, `keep_rule_threshold_exact` |
//! | Verify-after-encode: a miss stores raw and counts the error metric | `canary::verify_mismatch_stores_raw` (cfg `gluon_canary`) |
//!
//! ```sh
//! cargo test -p gluon-storage --release --test compress_adapter
//! GLUON_COMPRESS_SEEDS=20 cargo test -p gluon-storage --release --test compress_adapter
//! GLUON_COMPRESS_SEED=1234 cargo test -p gluon-storage --release --test compress_adapter
//! # The canaries (a separate target dir: the cfg rebuilds everything):
//! RUSTFLAGS='--cfg gluon_canary' CARGO_TARGET_DIR=<separate dir> \
//!   cargo test -p gluon-storage --release --test compress_adapter canary::
//! ```

use gluon_simd::SimdLevel;
use gluon_storage::Error;
use gluon_storage::compress::{
    Codec, HELD_OUT_BYTES, KeepScore, MAX_DICT_LEN, MAX_RAW_LEN, MIN_TRAIN_BYTES, Packed,
    TableDict, TableEncDict, ValueEncoder, isa_for, score_dictionary, train,
};
use gluon_storage::fs::SimRng;
use simdlz::{Compressor, EncoderDict, Isa};
use xxhash_rust::xxh3::{xxh3_64, xxh3_64_with_seed};

/// `coding::SEED_FILE`.
const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");

/// The `min_value_bytes` most tests pack with (not the default).
const MIN: usize = 512;

// ---------------------------------------------------------------- support

/// The Gluon SIMD levels this CPU runs that simdlz has a level for. AVX-512 has no simdlz level;
/// `isa_for` maps it to AVX2, so it is left out here.
fn levels() -> Vec<SimdLevel> {
    SimdLevel::available()
        .into_iter()
        .filter(|l| *l != SimdLevel::Avx512)
        .collect()
}

fn seeds() -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_COMPRESS_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_COMPRESS_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(6u64);
    (0..n).collect()
}

/// Canonical LEB128.
fn leb(mut v: u64) -> Vec<u8> {
    let mut out = Vec::new();
    loop {
        let b = (v & 0x7F) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            return out;
        }
        out.push(b | 0x80);
    }
}

const WORDS: [&str; 24] = [
    "the", "key", "value", "page", "table", "group", "run", "level", "flush", "compact", "merge",
    "cache", "read", "write", "block", "sequence", "snapshot", "manifest", "budget", "filter",
    "index", "region", "stream", "verify",
];

/// Compressible text-like bytes: JSON-ish records over a small vocabulary.
fn text(rng: &mut SimRng, n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n + 64);
    while v.len() < n {
        let id = rng.below(100_000);
        let a = WORDS[rng.below(WORDS.len() as u64) as usize];
        let b = WORDS[rng.below(WORDS.len() as u64) as usize];
        let c = WORDS[rng.below(WORDS.len() as u64) as usize];
        let rec = format!(
            "{{\"id\":{id},\"name\":\"{a} {b}\",\"tags\":[\"{c}\",\"{a}\"],\"ok\":{}}}\n",
            rng.below(2) == 1
        );
        v.extend_from_slice(rec.as_bytes());
    }
    v.truncate(n);
    v
}

fn random(rng: &mut SimRng, n: usize) -> Vec<u8> {
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

/// The fixed 65,535 B dictionary bytes of the tests (`TableEncDict::from_bytes`).
fn dict_bytes(seed: u64) -> Vec<u8> {
    text(&mut SimRng::new(seed), MAX_DICT_LEN)
}

/// One simdlz block, as `pack` must write it (bytes are the same on every level, so the detected
/// one is used).
fn direct_block(value: &[u8], enc: Option<&EncoderDict>) -> Vec<u8> {
    let mut out = Vec::new();
    Compressor::new()
        .compress_block_append(value, enc, &mut out)
        .expect("direct simdlz encode");
    out
}

/// The naive model of `pack` (which values it tries, the 12.5% gate, and the bytes it writes):
/// `None` is Raw.
fn model_pack(value: &[u8], enc: Option<&EncoderDict>, min: usize) -> Option<Vec<u8>> {
    let n = value.len();
    if n <= min || n > MAX_RAW_LEN || n == 0 {
        return None;
    }
    let mut v = leb(n as u64);
    v.extend_from_slice(&direct_block(value, enc));
    if v.len() > n - n / 8 { None } else { Some(v) }
}

/// Stored bytes of `value` through `pack`; panics unless it packs.
fn pack_stored(e: &mut ValueEncoder, value: &[u8], dict: Option<&TableEncDict>) -> Vec<u8> {
    let mut out = Vec::new();
    match e.pack(value, dict, MIN, &mut out) {
        Packed::Stored(n) => {
            assert_eq!(n, out.len(), "Stored(n) must be the bytes appended");
            out
        }
        Packed::Raw => panic!("a compressible {} B value came back Raw", value.len()),
    }
}

fn is_corruption<T: std::fmt::Debug>(r: &Result<T, Error>) -> bool {
    matches!(r, Err(Error::Corruption(_)))
}

/// Reads a varint: the number and its length.
fn read_leb(s: &[u8]) -> (usize, usize) {
    let (mut n, mut i) = (0usize, 0);
    loop {
        let b = s[i];
        n |= usize::from(b & 0x7F) << (7 * i);
        i += 1;
        if b & 0x80 == 0 {
            return (n, i);
        }
    }
}

/// A decode context of simdlz at `level`, bound to `dict`.
fn decoder(dict: &[u8], level: SimdLevel) -> simdlz::DictDecompressor {
    let dict = simdlz::Dict::new(dict).unwrap();
    simdlz::DictDecompressor::with_isa(&dict, isa_for(level)).unwrap()
}

/// `stored` is a varint of the value's length and a simdlz block that decodes to `value`.
#[track_caller]
fn check_unpack(d: &mut simdlz::DictDecompressor, stored: &[u8], value: &[u8], what: &str) {
    let (n, at) = read_leb(stored);
    let r = d
        .decompress_block_ref(&stored[at..], n)
        .unwrap_or_else(|e| panic!("{what}: decode: {e}"));
    assert!(r == value, "{what}: the decode returned other bytes");
}

/// Searches `random(r) ++ zeros(n - r)` values (over r, then over seeds)
/// for one whose model stored length (varint + block, no dictionary) is
/// exactly `want`. Deterministic.
fn value_with_stored_len(n: usize, want: usize) -> Vec<u8> {
    for seed in 0..32u64 {
        let mut rng = SimRng::new(0x5E4C_0000 + seed);
        let noise = random(&mut rng, n);
        for r in 0..=n {
            let mut v = noise[..r].to_vec();
            v.resize(n, 0);
            if leb(n as u64).len() + direct_block(&v, None).len() == want {
                return v;
            }
        }
    }
    panic!("no value of {n} B with a stored length of exactly {want} B (test search)");
}

// ---------------------------------------------------------------- codec, ISA

#[test]
fn codec_ids() {
    assert_eq!(Codec::None as u8, 0);
    assert_eq!(Codec::Simdlz as u8, 5);
    assert_eq!(Codec::from_byte(0).unwrap(), Codec::None);
    assert_eq!(Codec::from_byte(5).unwrap(), Codec::Simdlz);
    for b in (1..=255u8).filter(|b| *b != 5) {
        let r = Codec::from_byte(b);
        assert!(
            is_corruption(&r),
            "codec byte {b} gave {r:?} (1 to 4 are reserved)"
        );
    }
}

#[test]
fn isa_mapping() {
    assert_eq!(isa_for(SimdLevel::Scalar), Isa::Scalar);
    assert_eq!(isa_for(SimdLevel::Neon), Isa::Neon);
    assert_eq!(isa_for(SimdLevel::Sse42), Isa::Sse42);
    assert_eq!(isa_for(SimdLevel::Avx2), Isa::Avx2);
    // AVX-512 runs simdlz's AVX2 level.
    assert_eq!(isa_for(SimdLevel::Avx512), Isa::Avx2);

    // The process level: GLUON_SIMD if set, else detected (read once, where
    // gluon-simd reads it).
    let process = isa_for(gluon_simd::kernels().level());
    assert_eq!(ValueEncoder::new().unwrap().isa(), process);

    for l in levels() {
        let isa = isa_for(l);
        assert!(
            isa.is_available(),
            "{l}: mapped to an unavailable {}",
            isa.name()
        );
        assert_eq!(ValueEncoder::with_level(l).unwrap().isa(), isa, "{l}");
    }
    for l in [SimdLevel::Neon, SimdLevel::Sse42, SimdLevel::Avx2] {
        if !l.is_available() {
            assert!(
                ValueEncoder::with_level(l).is_err(),
                "{l}: unavailable level accepted"
            );
        }
    }
}

#[test]
fn dictionary_types() {
    let bytes = dict_bytes(1);
    let enc = TableEncDict::from_bytes(&bytes).unwrap();
    assert_eq!(enc.as_bytes(), &bytes[..]);
    assert_eq!(enc.id(), xxh3_64_with_seed(&bytes, SEED_FILE), "dict_id");
    assert!(TableEncDict::from_bytes(&vec![7u8; MAX_DICT_LEN + 1]).is_err());
    assert!(TableEncDict::from_bytes(&bytes[..1]).is_ok());

    assert!(
        TableDict::none().as_bytes().is_empty(),
        "slot 0 is Dict::new(&[])"
    );
    assert_eq!(TableDict::new(&bytes).unwrap().as_bytes(), &bytes[..]);
    assert!(TableDict::new(&vec![7u8; MAX_DICT_LEN + 1]).is_err());
}

// ---------------------------------------------------------------- round trip

/// 513..65,536 B: the bounds, the varint width changes (2 → 3 bytes at
/// 16,384), page sizes, and seeded sizes in between.
fn sizes() -> Vec<usize> {
    let mut v = vec![
        513, 514, 600, 1000, 1023, 1024, 1025, 1536, 2048, 4095, 4096, 4097, 8192, 16_383, 16_384,
        16_385, 32_768, 65_535, 65_536,
    ];
    for s in seeds() {
        let mut rng = SimRng::new(0x512E_0000 ^ s);
        v.push(513 + rng.below(65_536 - 513 + 1) as usize);
    }
    v
}

#[test]
fn roundtrip_513_to_65536_with_and_without_dictionary() {
    let db = dict_bytes(2);
    let model_enc = EncoderDict::new(&db).unwrap();
    // The fixtures pack under the model, with and without the dictionary.
    for (i, n) in sizes().into_iter().enumerate() {
        let value = text(&mut SimRng::new(0xC2_0000 + i as u64), n);
        assert!(
            model_pack(&value, Some(&model_enc), MIN).is_some(),
            "fixture {n} B, dict"
        );
        assert!(
            model_pack(&value, None, MIN).is_some(),
            "fixture {n} B, slot 0"
        );
    }
    let enc = TableEncDict::from_bytes(&db).unwrap();
    let mut e = ValueEncoder::new().unwrap();
    let mut decoders: Vec<(
        SimdLevel,
        simdlz::DictDecompressor,
        simdlz::DictDecompressor,
    )> = levels()
        .into_iter()
        .map(|l| (l, decoder(&db, l), decoder(&[], l)))
        .collect();
    for (i, n) in sizes().into_iter().enumerate() {
        let mut rng = SimRng::new(0xC2_0000 + i as u64);
        let value = text(&mut rng, n);
        // With the dictionary.
        let s = pack_stored(&mut e, &value, Some(&enc));
        assert_eq!(
            Some(&s),
            model_pack(&value, Some(&model_enc), MIN).as_ref(),
            "{n} B with a dictionary: bytes differ from varint + simdlz block"
        );
        // Without (slot 0).
        let s0 = pack_stored(&mut e, &value, None);
        assert_eq!(
            Some(&s0),
            model_pack(&value, None, MIN).as_ref(),
            "{n} B without a dictionary: bytes differ"
        );
        for (l, dd, d0) in decoders.iter_mut() {
            check_unpack(dd, &s, &value, &format!("{n} B, dict, {l}"));
            check_unpack(d0, &s0, &value, &format!("{n} B, slot 0, {l}"));
        }
    }
    assert_eq!(e.verify_errors(), 0);
}

#[test]
fn roundtrip_ff_and_zero_values() {
    let db = dict_bytes(3);
    let me = EncoderDict::new(&db).unwrap();
    for byte in [0xFFu8, 0x00] {
        for n in [513usize, 4096, 65_535, 65_536] {
            let v = vec![byte; n];
            for m in [model_pack(&v, Some(&me), MIN), model_pack(&v, None, MIN)] {
                let len = m.as_ref().map(Vec::len);
                assert!(
                    len.is_some(),
                    "fixture {n} x {byte:#04x}: model stored {len:?}"
                );
            }
        }
    }
    let enc = TableEncDict::from_bytes(&db).unwrap();
    let mut e = ValueEncoder::new().unwrap();
    let mut dd = decoder(&db, SimdLevel::Scalar);
    let mut d0 = decoder(&[], SimdLevel::Scalar);
    for byte in [0xFFu8, 0x00] {
        for n in [513usize, 4096, 65_535, 65_536] {
            let value = vec![byte; n];
            let s = pack_stored(&mut e, &value, Some(&enc));
            check_unpack(&mut dd, &s, &value, &format!("{n} x {byte:#04x}, dict"));
            let s0 = pack_stored(&mut e, &value, None);
            check_unpack(&mut d0, &s0, &value, &format!("{n} x {byte:#04x}, slot 0"));
        }
    }
}

// ---------------------------------------------------------------- the gate

#[test]
fn min_value_bytes_is_an_argument() {
    let mut rng = SimRng::new(0x313);
    let v1025 = text(&mut rng, 1025);
    // (min_value_bytes, raw_len, packs): raw_len <= min is Raw whatever
    // the encoder would do; the same value packs under a lower min.
    let cases = [
        (512, 512, false),
        (512, 513, true),
        (511, 512, true),
        (1024, 1024, false),
        (1024, 1025, true),
        (1025, 1025, false),
        (64, 64, false),
        (64, 400, true),
        (512, 400, false),
        (65_535, 65_536, true),
        (65_536, 65_536, false),
    ];
    // Runs of 0xFF at 400 B and under and past 1,025 B; text between.
    let value_of = |n: usize| {
        if n <= 400 || n > v1025.len() {
            vec![0xFF; n]
        } else {
            v1025[..n].to_vec()
        }
    };
    for (min, n, packs) in cases {
        let m = model_pack(&value_of(n), None, min).map(|m| m.len());
        assert_eq!(m.is_some(), packs, "fixture min {min}, {n} B: model {m:?}");
    }
    let mut e = ValueEncoder::new().unwrap();
    let mut d = decoder(&[], SimdLevel::Scalar);
    for (min, n, packs) in cases {
        let value = value_of(n);
        let mut out = vec![1, 2, 3];
        let got = e.pack(&value, None, min, &mut out);
        if packs {
            let Packed::Stored(k) = got else {
                panic!("min {min}, {n} B: Raw, want packed")
            };
            assert_eq!(out.len(), 3 + k);
            check_unpack(&mut d, &out[3..], &value, &format!("min {min}, {n} B"));
        } else {
            assert_eq!(got, Packed::Raw, "min {min}, {n} B: raw_len <= min packs");
            assert_eq!(out, vec![1, 2, 3], "min {min}, {n} B: out touched");
        }
    }
}

#[test]
fn pack_appends_and_truncates_back_on_raw() {
    let mut rng = SimRng::new(0xA99);
    let prefix: Vec<u8> = random(&mut rng, 777);
    let good = text(&mut rng, 3000);
    let bad = random(&mut rng, 3000);
    assert!(model_pack(&good, None, MIN).is_some() && model_pack(&bad, None, MIN).is_none());
    let mut e = ValueEncoder::new().unwrap();
    let mut out = prefix.clone();
    let Packed::Stored(k) = e.pack(&good, None, MIN, &mut out) else {
        panic!("compressible value came back Raw")
    };
    assert_eq!(out.len(), prefix.len() + k);
    assert_eq!(
        &out[..prefix.len()],
        &prefix[..],
        "pack must never clear out"
    );
    assert_eq!(
        Some(&out[prefix.len()..].to_vec()),
        model_pack(&good, None, MIN).as_ref()
    );
    let before = out.clone();
    assert_eq!(e.pack(&bad, None, MIN, &mut out), Packed::Raw);
    assert_eq!(out, before, "a gate miss must truncate out back exactly");
    // A second packed value appends after the first.
    let Packed::Stored(k2) = e.pack(&good, None, MIN, &mut out) else {
        panic!("compressible value came back Raw")
    };
    assert_eq!(out.len(), before.len() + k2);
    assert_eq!(&out[..before.len()], &before[..]);
}

#[test]
fn incompressible_value_is_raw() {
    let me = EncoderDict::new(&dict_bytes(4)).unwrap();
    let values: Vec<Vec<u8>> = [513usize, 1536, 4096, 65_536]
        .into_iter()
        .enumerate()
        .map(|(i, n)| random(&mut SimRng::new(0xBAD0 + i as u64), n))
        .collect();
    for v in &values {
        assert!(model_pack(v, None, MIN).is_none() && model_pack(v, Some(&me), MIN).is_none());
    }
    let enc = TableEncDict::from_bytes(&dict_bytes(4)).unwrap();
    let mut e = ValueEncoder::new().unwrap();
    for value in values {
        let n = value.len();
        for dict in [None, Some(&enc)] {
            let mut out = vec![9u8; 5];
            assert_eq!(
                e.pack(&value, dict, MIN, &mut out),
                Packed::Raw,
                "{n} B random, dict {}",
                dict.is_some()
            );
            assert_eq!(out, vec![9u8; 5], "{n} B random: out touched");
        }
    }
    assert_eq!(e.verify_errors(), 0, "a gate miss is not a verify error");
}

#[test]
fn oversize_and_tiny_values_are_raw() {
    let mut rng = SimRng::new(0x0E);
    // Past MAX_RAW_LEN: such a value is never packed.
    let big = text(&mut rng, MAX_RAW_LEN + 1);
    let mut e = ValueEncoder::new().unwrap();
    let mut out = vec![4u8];
    assert_eq!(e.pack(&big, None, MIN, &mut out), Packed::Raw);
    assert_eq!(out, vec![4u8]);
    // Under min_value_bytes 0: an empty value and a 1-byte value (a packed value has a
    // raw length of 2 or more and is shorter than it) are Raw, no panic.
    for v in [&[][..], &[0xFF][..], &[0xFF, 0xFF][..]] {
        assert_eq!(e.pack(v, None, 0, &mut out), Packed::Raw, "{} B", v.len());
        assert_eq!(out, vec![4u8]);
    }
}

#[test]
fn gate_cutoff_both_sides() {
    // Keep iff stored <= raw - raw / 8 (stored counts the varint and the
    // whole block).
    let fixtures: Vec<(usize, usize, Vec<u8>, Vec<u8>)> = [600usize, 1024, 4096, 20_000]
        .into_iter()
        .map(|n| {
            let cut = n - n / 8;
            (
                n,
                cut,
                value_with_stored_len(n, cut),
                value_with_stored_len(n, cut + 1),
            )
        })
        .collect();
    let mut e = ValueEncoder::new().unwrap();
    let mut d = decoder(&[], SimdLevel::Scalar);
    for (n, cut, at, over) in fixtures {
        let mut out = Vec::new();
        assert_eq!(
            e.pack(&at, None, MIN, &mut out),
            Packed::Stored(cut),
            "{n} B stored in exactly raw - raw/8 = {cut} B must pack"
        );
        check_unpack(&mut d, &out, &at, &format!("{n} B at the cutoff"));
        let mut out = Vec::new();
        assert_eq!(
            e.pack(&over, None, MIN, &mut out),
            Packed::Raw,
            "{n} B stored in {} B (one over the cutoff) must be Raw",
            cut + 1
        );
        assert!(out.is_empty());
    }
    assert_eq!(e.verify_errors(), 0);
}

// ---------------------------------------------------------------- determinism

#[test]
fn identical_bytes_across_levels_and_contexts() {
    let da = dict_bytes(9);
    let dbb = dict_bytes(10);
    let mut rng = SimRng::new(0x1DE);
    let values: Vec<Vec<u8>> = (0..24)
        .map(|i| text(&mut rng, [513, 1536, 4096, 65_536][i % 4]))
        .collect();
    let (ma, mb) = (
        EncoderDict::new(&da).unwrap(),
        EncoderDict::new(&dbb).unwrap(),
    );
    for (i, v) in values.iter().enumerate() {
        let m = [Some(&ma), Some(&mb), None][i % 3];
        assert!(model_pack(v, m, MIN).is_some(), "fixture value {i}");
    }
    let ea = TableEncDict::from_bytes(&da).unwrap();
    let eb = TableEncDict::from_bytes(&dbb).unwrap();
    let pick = |i: usize| match i % 3 {
        0 => Some(&ea),
        1 => Some(&eb),
        _ => None,
    };
    // Fresh contexts, one per value, at the first level: the reference.
    let reference: Vec<Vec<u8>> = values
        .iter()
        .enumerate()
        .map(|(i, v)| pack_stored(&mut ValueEncoder::new().unwrap(), v, pick(i)))
        .collect();
    for l in levels() {
        // One reused context per level, its dictionary switching per value.
        let mut e = ValueEncoder::with_level(l).unwrap();
        for (i, v) in values.iter().enumerate() {
            let s = pack_stored(&mut e, v, pick(i));
            assert!(
                s == reference[i],
                "{l}: value {i}: bytes differ from a fresh context"
            );
        }
        assert_eq!(e.verify_errors(), 0, "{l}");
        // One reused decoder, rebound per value, against fresh ones.
        let empty: &[u8] = &[];
        let mut d = decoder(empty, l);
        for (i, v) in values.iter().enumerate() {
            let t = [da.as_slice(), dbb.as_slice(), empty][i % 3];
            d.rebind(&simdlz::Dict::new(t).unwrap());
            check_unpack(
                &mut d,
                &reference[i],
                v,
                &format!("{l}: value {i}, rebound"),
            );
            let mut fresh = decoder(t, l);
            check_unpack(
                &mut fresh,
                &reference[i],
                v,
                &format!("{l}: value {i}, fresh"),
            );
        }
    }
}

#[test]
fn pack_matches_model_differential() {
    let da = dict_bytes(11);
    let ea = TableEncDict::from_bytes(&da).unwrap();
    let ma = EncoderDict::new(&da).unwrap();
    let ta = simdlz::Dict::new(&da).unwrap();
    let none = simdlz::Dict::new(&[]).unwrap();
    for seed in seeds() {
        let mut rng = SimRng::new(0xD1FF_0000 ^ seed);
        let mut e = ValueEncoder::new().unwrap();
        let mut d = decoder(&[], SimdLevel::Scalar);
        let mut out = Vec::new();
        let mut placed: Vec<(usize, usize, Vec<u8>, bool)> = Vec::new();
        for step in 0..64 {
            let n = match rng.below(6) {
                0 => rng.below(600) as usize,
                1 => 500 + rng.below(40) as usize,
                2 => MAX_RAW_LEN - rng.below(4) as usize,
                3 => MAX_RAW_LEN + rng.below(3) as usize,
                _ => rng.below(20_000) as usize,
            };
            let value = match rng.below(5) {
                0 => random(&mut rng, n),
                1 => vec![0xFF; n],
                2 => {
                    let mut v = text(&mut rng, n);
                    let k = rng.below(n as u64 + 1) as usize;
                    let noise = random(&mut rng, k);
                    v[..k].copy_from_slice(&noise);
                    v
                }
                _ => text(&mut rng, n),
            };
            let min = [64usize, 512, 512, 1024, 4096][rng.below(5) as usize];
            let with = rng.below(2) == 1;
            let want = model_pack(&value, if with { Some(&ma) } else { None }, min);
            let start = out.len();
            let got = e.pack(&value, if with { Some(&ea) } else { None }, min, &mut out);
            let ctx = format!("seed {seed} step {step}: {n} B, min {min}, dict {with}");
            match (&want, got) {
                (None, Packed::Raw) => assert_eq!(out.len(), start, "{ctx}: out touched"),
                (Some(w), Packed::Stored(k)) => {
                    assert_eq!(k, w.len(), "{ctx}: stored length");
                    assert!(out[start..] == w[..], "{ctx}: bytes differ from the model");
                    placed.push((start, k, value, with));
                }
                (w, g) => panic!(
                    "{ctx}: got {g:?}, model says {}",
                    if w.is_some() { "packed" } else { "Raw" }
                ),
            }
        }
        assert_eq!(e.verify_errors(), 0, "seed {seed}");
        // Every placed value decodes from its range of the shared buffer.
        for (i, (start, k, value, with)) in placed.iter().enumerate() {
            d.rebind(if *with { &ta } else { &none });
            check_unpack(
                &mut d,
                &out[*start..start + k],
                value,
                &format!("seed {seed} value {i}"),
            );
        }
    }
}

/// Golden: XXH3-64 of the stored bytes of `golden_input()` with and then without the dictionary,
/// pinned to the vendored simdlz revision (an encoder golden: regenerated only when simdlz is
/// updated).
const GOLDEN_PACK_XXH3: u64 = 0x4df7_a279_5960_c5fe;

fn golden_input() -> (Vec<u8>, Vec<u8>) {
    let d = dict_bytes(0x601D);
    let v = text(&mut SimRng::new(0x601D_0001), 1536);
    (d, v)
}

#[test]
fn golden_pack_bytes() {
    let (d, v) = golden_input();
    // The model's bytes are checked first, so a wrong golden shows apart from a wrong `pack`.
    let me = EncoderDict::new(&d).unwrap();
    let mut want = model_pack(&v, Some(&me), MIN).expect("golden value packs with the dictionary");
    want.extend_from_slice(&model_pack(&v, None, MIN).expect("golden value packs without"));
    let got = xxh3_64(&want);
    assert_eq!(
        got,
        GOLDEN_PACK_XXH3,
        "golden pack bytes changed: got {got:#018x} ({} B)",
        want.len()
    );

    let enc = TableEncDict::from_bytes(&d).unwrap();
    let mut out = Vec::new();
    for l in levels() {
        out.clear();
        let mut e = ValueEncoder::with_level(l).unwrap();
        assert!(matches!(
            e.pack(&v, Some(&enc), MIN, &mut out),
            Packed::Stored(_)
        ));
        assert!(matches!(e.pack(&v, None, MIN, &mut out), Packed::Stored(_)));
        assert!(out == want, "{l}: pack bytes differ from the golden");
    }
}

// ---------------------------------------------------------------- train, keep rule

/// A prefix of whole values in entry order: small values (at or under
/// `MIN`) between 1,536 B text candidates.
fn prefix_values(seed: u64, candidates: usize) -> Vec<Vec<u8>> {
    let mut rng = SimRng::new(seed);
    let mut v = Vec::new();
    for i in 0..candidates {
        v.push(text(&mut rng, 1536));
        if i % 3 == 0 {
            v.push(text(&mut rng, MIN)); // exactly MIN: not a candidate
            v.push(text(&mut rng, 100));
        }
    }
    v
}

#[test]
fn train_wraps_trainer_on_candidates() {
    let samples = prefix_values(0x7A, 200); // 300 KiB of candidates
    let refs: Vec<&[u8]> = samples.iter().map(|v| v.as_slice()).collect();
    let cands: Vec<&[u8]> = refs.iter().copied().filter(|v| v.len() > MIN).collect();
    let direct = simdlz::train_encoder_dictionary(&cands, 65_535).unwrap();

    let t = train(&refs, MIN)
        .unwrap()
        .expect("300 KiB of candidates trains a dictionary");
    assert_eq!(
        t.as_bytes(),
        direct.as_bytes(),
        "train() must be train_encoder_dictionary(candidates in entry order, 65,535)"
    );
    assert!(t.as_bytes().len() <= MAX_DICT_LEN);
    assert_eq!(t.id(), xxh3_64_with_seed(direct.as_bytes(), SEED_FILE));
    // Deterministic.
    let t2 = train(&refs, MIN).unwrap().unwrap();
    assert_eq!(t2.as_bytes(), t.as_bytes());

    // The trained index (the replay build), not EncoderDict::new of the
    // bytes: pack with it equals the direct trained encoder's bytes.
    let mut e = ValueEncoder::new().unwrap();
    let mut rng = SimRng::new(0x7A7A);
    let mut d = decoder(t.as_bytes(), SimdLevel::Scalar);
    for i in 0..16 {
        let v = text(&mut rng, 513 + 211 * i);
        let s = pack_stored(&mut e, &v, Some(&t));
        assert_eq!(
            Some(&s),
            model_pack(&v, Some(&direct), MIN).as_ref(),
            "value {i}"
        );
        check_unpack(&mut d, &s, &v, &format!("trained dict, value {i}"));
    }
}

/// The trainer sees at most 24,576 samples: the first candidates, in order.
#[test]
fn train_takes_at_most_24576_samples() {
    const MAX: usize = 24_576;
    let mut rng = SimRng::new(0x7A57);
    // Every tenth value is no candidate, and does not count.
    let vals: Vec<Vec<u8>> = (0..30_000)
        .map(|i| text(&mut rng, if i % 10 == 9 { 128 } else { 129 }))
        .collect();
    let refs: Vec<&[u8]> = vals.iter().map(Vec::as_slice).collect();
    let cands: Vec<&[u8]> = refs.iter().copied().filter(|v| v.len() > 128).collect();
    assert!(cands.len() > MAX, "fixture: {} candidates", cands.len());
    let of = |s: &[&[u8]]| simdlz::train_encoder_dictionary(s, 65_535).unwrap();
    let want = of(&cands[..MAX]);
    assert_ne!(want.as_bytes(), of(&cands).as_bytes(), "fixture: the cap");
    let got = train(&refs, 128).unwrap().expect("3 MiB of candidates");
    assert!(
        got.as_bytes() == want.as_bytes(),
        "train() must train on the first {MAX} of {} candidates",
        cands.len()
    );
}

#[test]
fn train_small_table_threshold() {
    // Exactly MIN_TRAIN_BYTES of candidates trains; one byte fewer does not.
    assert_eq!(MIN_TRAIN_BYTES, 262_144);
    let mut rng = SimRng::new(0x5AA1);
    let mut vals: Vec<Vec<u8>> = (0..256).map(|_| text(&mut rng, 1024)).collect();
    let refs: Vec<&[u8]> = vals.iter().map(|v| v.as_slice()).collect();
    assert!(
        train(&refs, MIN).unwrap().is_some(),
        "262,144 B of candidates"
    );
    vals.last_mut().unwrap().pop(); // 1,023 B: still a candidate
    // Plenty of non-candidates do not count.
    for _ in 0..1000 {
        vals.push(text(&mut rng, MIN));
    }
    let refs: Vec<&[u8]> = vals.iter().map(|v| v.as_slice()).collect();
    assert!(
        train(&refs, MIN).unwrap().is_none(),
        "262,143 B of candidates"
    );
    assert!(train(&[], MIN).unwrap().is_none(), "no samples");
}

#[test]
fn train_min_value_bytes_is_an_argument() {
    let mut rng = SimRng::new(0x600);
    let vals: Vec<Vec<u8>> = (0..500).map(|_| text(&mut rng, 600)).collect(); // 300,000 B
    let refs: Vec<&[u8]> = vals.iter().map(|v| v.as_slice()).collect();
    assert!(
        train(&refs, 599).unwrap().is_some(),
        "600 B values are candidates at 599"
    );
    assert!(
        train(&refs, 600).unwrap().is_none(),
        "600 B values are not candidates at 600"
    );
}

#[test]
fn keep_rule_compressible_and_random() {
    // Table expected to hold 64 MiB of candidates (the saving is scaled to the table's expected
    // candidate bytes).
    const TABLE: u64 = 64 << 20;

    // Compressible: trained on a text prefix, scored on held-out text.
    let prefix = prefix_values(0x4EE9, 200);
    let refs: Vec<&[u8]> = prefix.iter().map(|v| v.as_slice()).collect();
    let mut rng = SimRng::new(0x4EE9_0001);
    let held: Vec<Vec<u8>> = (0..120).map(|_| text(&mut rng, 1536)).collect(); // 180 KiB
    assert!(held.iter().map(Vec::len).sum::<usize>() <= HELD_OUT_BYTES);
    let held_refs: Vec<&[u8]> = held.iter().map(|v| v.as_slice()).collect();
    // Random: trained on random values (the trainer still returns a
    // dictionary), scored on held-out random values.
    let mut rng2 = SimRng::new(0x4A4D);
    let rprefix: Vec<Vec<u8>> = (0..200).map(|_| random(&mut rng2, 1536)).collect();
    let rrefs: Vec<&[u8]> = rprefix.iter().map(|v| v.as_slice()).collect();
    let rheld: Vec<Vec<u8>> = (0..120).map(|_| random(&mut rng2, 1536)).collect();
    let rheld_refs: Vec<&[u8]> = rheld.iter().map(|v| v.as_slice()).collect();
    // The fixtures under the model (the direct trainer, model_pack): the
    // text dictionary clears the bar by far, the random one saves nothing.
    for (pre, h, keep) in [(&refs, &held_refs, true), (&rrefs, &rheld_refs, false)] {
        let cands: Vec<&[u8]> = pre.iter().copied().filter(|v| v.len() > MIN).collect();
        let md = simdlz::train_encoder_dictionary(&cands, 65_535).unwrap();
        let (mut raw, mut without, mut with) = (0u64, 0u64, 0u64);
        for v in h.iter() {
            let len = |m: Option<Vec<u8>>| m.map_or(v.len(), |m| m.len()) as u64;
            raw += v.len() as u64;
            without += len(model_pack(v, None, MIN));
            with += len(model_pack(v, Some(&md), MIN));
        }
        let scaled = (without.saturating_sub(with)) as u128 * TABLE as u128 / raw as u128;
        let bar = 2 * md.as_bytes().len() as u128;
        if keep {
            assert!(
                scaled > 4 * bar,
                "fixture: text saving {scaled} vs bar {bar}"
            );
        } else {
            assert_eq!(without, raw, "fixture: random values are all raw");
            assert!(
                scaled * 4 < bar,
                "fixture: random saving {scaled} vs bar {bar}"
            );
        }
    }

    let mut e = ValueEncoder::new().unwrap();
    let dict = train(&refs, MIN).unwrap().unwrap();
    let s = score_dictionary(&mut e, &dict, &held_refs, MIN);
    assert_eq!(s.held_out_raw, 120 * 1536);
    assert!(s.stored_without <= s.held_out_raw);
    assert!(
        s.stored_with < s.stored_without,
        "the dictionary must help on its own text: {s:?}"
    );
    assert!(
        s.keep(dict.as_bytes().len(), TABLE),
        "compressible: keep, {s:?}"
    );

    // Values at or under min_value_bytes are not candidates: not scored.
    let mut mixed = held_refs.clone();
    let small: Vec<Vec<u8>> = (0..50).map(|_| text(&mut rng, MIN)).collect();
    for (i, v) in small.iter().enumerate() {
        mixed.insert(i * 2, v.as_slice());
    }
    assert_eq!(score_dictionary(&mut e, &dict, &mixed, MIN), s);

    let rdict = train(&rrefs, MIN)
        .unwrap()
        .expect("300 KiB of candidates trains");
    let r = score_dictionary(&mut e, &rdict, &rheld_refs, MIN);
    assert_eq!(r.held_out_raw, 120 * 1536);
    assert_eq!(
        r.stored_without, r.held_out_raw,
        "random values are stored raw: their stored length is their raw length"
    );
    assert!(r.stored_with <= r.held_out_raw);
    assert!(
        !r.keep(rdict.as_bytes().len(), TABLE),
        "random: drop, {r:?}"
    );
    assert_eq!(e.verify_errors(), 0);
}

#[test]
fn keep_rule_threshold_exact() {
    // saving = without - with, scaled by table / held_out_raw; keep iff
    // the scaled saving > 2 × dict_len.
    let s = KeepScore {
        held_out_raw: 1000,
        stored_without: 900,
        stored_with: 400,
    };
    assert!(
        !s.keep(250, 1000),
        "saving 500 == 2 × 250: not more than twice"
    );
    assert!(s.keep(249, 1000), "saving 500 > 2 × 249");
    assert!(!s.keep(500, 2000), "scaled 1000 == 2 × 500");
    assert!(s.keep(499, 2000), "scaled 1000 > 2 × 499");
    assert!(!s.keep(125, 500), "scaled 250 == 2 × 125");
    assert!(s.keep(124, 500));
    // A 65,535 B dictionary: the bar is 131,070 B of scaled saving.
    assert!(!s.keep(65_535, 262_140), "scaled 131,070 == 2 × 65,535");
    assert!(s.keep(65_535, 262_142), "scaled 131,071 > 2 × 65,535");
    assert!(!s.keep(65_535, 132_000), "scaled 66,000 < 131,070");
    // No saving, or a loss: drop (and no underflow).
    let none = KeepScore {
        held_out_raw: 1000,
        stored_without: 900,
        stored_with: 900,
    };
    assert!(!none.keep(1, 1 << 40));
    let worse = KeepScore {
        held_out_raw: 1000,
        stored_without: 900,
        stored_with: 950,
    };
    assert!(!worse.keep(1, 1 << 40));
    // Large tables do not overflow the scaling.
    let big = KeepScore {
        held_out_raw: 262_144,
        stored_without: 262_144,
        stored_with: 1,
    };
    assert!(big.keep(65_535, u64::MAX / 2));
}

/// "More than twice" is strict and exact; a scaled saving with a fraction above the bar keeps the
/// dictionary (`saving × table > 2 × dict_len × held_out_raw`, not the floored quotient).
#[test]
fn keep_rule_strict_with_a_fractional_scaled_saving() {
    // saving 131,071 × 262,143 / 262,144 = 131,070.4999… > 131,070.
    let s = KeepScore {
        held_out_raw: 262_144,
        stored_without: 262_144,
        stored_with: 131_073,
    };
    assert!(
        s.keep(65_535, 262_143),
        "scaled 131,070.4999… > 2 × 65,535 = 131,070: keep"
    );
    assert!(
        !s.keep(65_536, 262_143),
        "scaled 131,070.4999… < 2 × 65,536 = 131,072: drop"
    );
    // saving 5 × 5 / 10 = 2.5 > 2 × 1.
    let t = KeepScore {
        held_out_raw: 10,
        stored_without: 10,
        stored_with: 5,
    };
    assert!(t.keep(1, 5), "scaled 2.5 > 2 × 1: keep");
    assert!(!t.keep(2, 5), "scaled 2.5 < 2 × 2: drop");
    assert!(!t.keep(1, 4), "scaled 2 == 2 × 1: not more than twice");
    // No held-out bytes: no evidence, drop, no division by zero.
    let z = KeepScore {
        held_out_raw: 0,
        stored_without: 10,
        stored_with: 5,
    };
    assert!(!z.keep(1, 1 << 40), "held_out_raw 0: drop");
    assert!(!z.keep(0, u64::MAX), "held_out_raw 0, dict_len 0: drop");
}

/// The simdlz context sizes `simdlz_smoke` pins.
const COMPRESSOR_BYTES: usize = 106_528;
const COMPRESSOR_DICT_64K_BYTES: usize = 122_912;
/// What the encoder's verify decode holds: room for a value of 65,536 B, and two dictionaries of
/// 48 B, both empty here: the table's, and one that stays empty for blocks packed without it.
const VERIFY_BYTES: usize = 65_536 + 192 + 2 * 48;

/// Each context reserves its buffers at construction, so `memory_bytes` is its full size right
/// after `new`, before any value: the encoder's `Compressor` plus what its verify decode holds.
#[test]
fn contexts_reserve_at_creation() {
    for l in levels() {
        let e = ValueEncoder::with_level(l).unwrap();
        assert_eq!(
            e.memory_bytes(),
            COMPRESSOR_BYTES + VERIFY_BYTES,
            "{l}: ValueEncoder::memory_bytes after with_level"
        );
    }
    // Packing does not grow the encoder; both of its contexts grow once, on
    // the first value with a 65,535 B dictionary.
    let mut e = ValueEncoder::new().unwrap();
    let before = e.memory_bytes();
    let mut out = Vec::new();
    let v = text(&mut SimRng::new(0xC0DE), 4000);
    assert!(matches!(e.pack(&v, None, MIN, &mut out), Packed::Stored(_)));
    assert_eq!(e.memory_bytes(), before, "a pack without a dictionary");
    let enc = TableEncDict::from_bytes(&dict_bytes(21)).unwrap();
    out.clear();
    e.pack(&v, Some(&enc), MIN, &mut out);
    assert_eq!(
        e.memory_bytes(),
        COMPRESSOR_DICT_64K_BYTES + VERIFY_BYTES + 65_535,
        "after a value with a 65,535 B dictionary"
    );
    out.clear();
    e.pack(&v, Some(&enc), MIN, &mut out);
    e.pack(&v, None, MIN, &mut out);
    assert_eq!(
        e.memory_bytes(),
        COMPRESSOR_DICT_64K_BYTES + VERIFY_BYTES + 65_535,
        "a value without a dictionary: the verify decode keeps its copy for the next one with it"
    );
}

// ---------------------------------------------------------------- canaries

/// Compiled only with `RUSTFLAGS='--cfg gluon_canary'` (a planted bug
/// applies to the planting thread only).
#[cfg(gluon_canary)]
mod canary {
    use gluon_storage::compress::canary::{Canary, plant};

    use super::*;

    #[test]
    fn verify_mismatch_stores_raw() {
        let mut e = ValueEncoder::new().unwrap();
        let v = text(&mut SimRng::new(0x7E), 1536);
        let enc = TableEncDict::from_bytes(&dict_bytes(12)).unwrap();
        plant(Some(Canary::VerifyMismatch));
        let mut out = vec![1u8, 2, 3];
        let a = e.pack(&v, None, MIN, &mut out);
        let b = e.pack(&v, Some(&enc), MIN, &mut out);
        let errors = e.verify_errors();
        plant(None);
        assert_eq!(a, Packed::Raw, "a verify miss stores the value raw");
        assert_eq!(b, Packed::Raw, "a verify miss stores the value raw (dict)");
        assert_eq!(out, vec![1u8, 2, 3], "a verify miss truncates out back");
        assert_eq!(errors, 2, "each verify miss counts one error");
        assert!(matches!(e.pack(&v, None, MIN, &mut out), Packed::Stored(_)));
        assert_eq!(e.verify_errors(), 2);
    }
}
