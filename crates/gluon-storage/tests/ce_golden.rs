//! One compaction output, its encoder bytes pinned to simdlz `REVISION` (`5408990`).
//!
//! A dictionary is trained on the candidates in the first 4 MiB of an output, its prefix. The input
//! is built so that the samples are the same whatever exactly counts towards those 4 MiB:
//!
//! - **A:** candidates (compressible text of 1,500-2,500 B, one in 50 of
//!   9,000 B, one in 40 random) up to about 3.95 MiB under the largest
//!   plausible measure (key, value and a 16 B overhead per entry, as
//!   `compaction::ENTRY_OVERHEAD`);
//! - **B:** values of 100-400 B (no candidate) to about 4.05 MiB under
//!   the smallest measure (values only), so the 4 MiB prefix
//!   (4,194,304 B) ends inside B whether it counts values only, user
//!   keys, internal keys or a per-entry overhead too, and whether the
//!   entry that crosses 4 MiB is in it or not (checked in [`input`]);
//! - **C:** candidates as in A, to about 5.25 MiB of values (the
//!   held-out values and the rest).
//!
//! So the samples are exactly A's candidates, in order; the dictionary is `compress::train(A's
//! values, 512)`; the keep rule keeps it by a wide margin under the smallest plausible scaling (the
//! prefix's and the held-out's candidate bytes; checked below); and no batch is in skip mode (fewer
//! than 1 in 16 failing is impossible: one in 40 is random). The reference table is then written by
//! `Table2Builder` with `set_dictionary` and every value packed with that `EncoderDict`
//! (`ValueEncoder::pack`), the rest raw.
//!
//! - `the_reference_matches_the_engine_with_compression_off`: the reference written raw equals the
//!   engine's codec-0 compaction output byte for byte, so the reference's builder settings are the
//!   engine's.
//! - `the_reference_is_pinned`: the reference with the dictionary, under a fixed identity, has the
//!   pinned XXH3-64, and `vendor/simdlz/REVISION` is the one it was pinned at.
//! - `the_compaction_output_is_the_golden_reference`: the engine's compaction output (raw L0 input,
//!   compression on) equals the reference under the output's identity.
//!
//! Run: `cargo test -p gluon-storage --release --test ce_golden`. `GLUON_BLESS=1` with the test name
//! `the_reference_is_pinned` records the digest again.

mod audit_util;
mod bless_util;
mod cc_util;
mod cd_util;
mod ce_util;
mod verify_util;

use gluon_storage::compress::{self, Codec, Packed, TableEncDict, ValueEncoder};
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::{Kind, Seq};
use gluon_storage::page::{BuilderConfig, ObjectIdentity};
use gluon_storage::table2::{MemSink, Table2Builder, Table2Options};

use ce_util::*;

/// simdlz's revision the digest was recorded at.
const REVISION: &str = "ba360da857dc9ae1a03a6296a8e1c766369d01df";
/// XXH3-64 of the reference table under [`FIXED`].
const GOLDEN: u64 = 0xb3f5_3483_0b71_1059;
/// The identity the golden digest is taken under.
const FIXED: ObjectIdentity = ObjectIdentity {
    store_uuid: [0xCE; 16],
    origin_shard: 0,
    object_id: 0xCE,
    nonce: 0xCE00_00CE,
};

fn layout() -> gluon_storage::db::ValueLayout {
    cc_util::ilv4()
}

/// The entries (module docs) and the index where B ends (C's first).
type Pairs = Vec<(Vec<u8>, Vec<u8>)>;
type Ents = Vec<(Vec<u8>, Seq, Vec<u8>)>;

fn input() -> (Pairs, usize, usize) {
    const MIB: usize = 1 << 20;
    /// The largest plausible per-entry overhead of the prefix measure.
    const OVERHEAD: usize = 16;
    let mut r = SimRng::new(0xCE_601D);
    let mut v = Vec::new();
    // `big`: key, value and OVERHEAD per entry (the largest measure);
    // `small`: values only (the smallest).
    let (mut big, mut small) = (0usize, 0usize);
    let mut i = 0u64;
    let cand = |r: &mut SimRng, i: u64| -> Vec<u8> {
        if i % 40 == 7 {
            let n = 1_500 + r.below(1_000) as usize;
            noise(r, n)
        } else if i % 50 == 3 {
            text(r, 9_000)
        } else {
            let n = 1_500 + r.below(1_000) as usize;
            text(r, n)
        }
    };
    let push = |v: &mut Pairs, k: Vec<u8>, val: Vec<u8>, big: &mut usize, small: &mut usize| {
        *big += OVERHEAD + k.len() + val.len();
        *small += val.len();
        v.push((k, val));
    };
    while big < MIB * 395 / 100 {
        let (k, val) = (key(i), cand(&mut r, i));
        push(&mut v, k, val, &mut big, &mut small);
        i += 1;
    }
    let a_end = v.len();
    // The premise: even under the largest measure, A and B's first entry
    // end before 4 MiB, so the prefix (with or without the crossing
    // entry) reaches into B.
    assert!(
        big + OVERHEAD + 16 + 400 < compress::PREFIX_BYTES,
        "fixture: A ends at {big} B under the largest measure"
    );
    while small < MIB * 405 / 100 {
        let n = 100 + r.below(300) as usize;
        let (k, val) = (key(i), text(&mut r, n));
        push(&mut v, k, val, &mut big, &mut small);
        i += 1;
    }
    let b_end = v.len();
    // ... and even under the smallest, B ends past 4 MiB.
    assert!(
        small > compress::PREFIX_BYTES,
        "fixture: B ends at {small} B of values"
    );
    while small < MIB * 525 / 100 {
        let (k, val) = (key(i), cand(&mut r, i));
        push(&mut v, k, val, &mut big, &mut small);
        i += 1;
    }
    (v, a_end, b_end)
}

fn cfg() -> BuilderConfig {
    BuilderConfig {
        inline_max: C as usize,
        old_inline_max: 0,
        value_layout: layout(),
        lean_pages: false,
        ..BuilderConfig::default()
    }
}

/// The reference table of `ents` (key, seq, value) under `id`, every value
/// packed with `dict` where it packs (none: all raw).
fn reference(
    ents: &[(Vec<u8>, Seq, Vec<u8>)],
    id: ObjectIdentity,
    dict: Option<&TableEncDict>,
) -> Vec<u8> {
    let o = Table2Options {
        groups: cfg(),
        ..Table2Options::default()
    };
    let mut b = Table2Builder::new(MemSink::default(), o, id).expect("builder");
    if let Some(d) = dict {
        b.set_dictionary(d.as_bytes()).expect("set_dictionary");
    }
    let mut enc = ValueEncoder::new().expect("encoder");
    let mut out = Vec::new();
    for (k, seq, v) in ents {
        out.clear();
        match dict.map(|d| enc.pack(v, Some(d), MIN, &mut out)) {
            Some(Packed::Stored(_)) => b.add_packed(k, *seq, &out).expect("add_packed"),
            _ => b.add(k, *seq, Kind::Value, v).expect("add"),
        }
    }
    let (sink, _) = b.finish().expect("finish");
    sink.pages.as_flattened().to_vec()
}

/// The trained dictionary: A's values (module docs).
fn dictionary(pairs: &[(Vec<u8>, Vec<u8>)], a_end: usize) -> TableEncDict {
    let samples: Vec<&[u8]> = pairs[..a_end].iter().map(|(_, v)| v.as_slice()).collect();
    compress::train(&samples, MIN)
        .expect("train")
        .expect("fixture: A's candidates are above 256 KiB")
}

/// Writes the input under compression off, flushes, reopens under
/// `codec` and compacts it all into one L1 table: its info and entries.
fn engine(codec: Codec) -> (SimFs, verify_util::TableInfo, Ents) {
    let (pairs, _, _) = input();
    let fs = SimFs::new();
    let db = open(&fs, &off(layout()), "golden");
    put_all(&db, &pairs, "golden");
    db.flush().unwrap();
    db.close().unwrap();
    let db = open(&fs, &opts(layout(), codec), "golden");
    db.compact_all().unwrap();
    db.close().unwrap();
    let ts = tables(&fs);
    assert!(
        ts.len() == 1 && ts[0].level == 1,
        "fixture: one L1 table: {}",
        describe(&ts)
    );
    let t = ts[0].clone();
    let a = verify_util::arc(&fs);
    let ents = logical(&a, &t, "golden")
        .into_iter()
        .map(|(k, s, v)| (k, s, v.expect("no tombstone")))
        .collect::<Vec<_>>();
    (fs, t, ents)
}

#[test]
fn the_reference_matches_the_engine_with_compression_off() {
    let (_, t, ents) = engine(Codec::None);
    let (pairs, _, _) = input();
    assert_eq!(
        ents.len(),
        pairs.len(),
        "fixture: every entry in the output"
    );
    let r = reference(&ents, t.identity(), None);
    let bytes = without_form(&t);
    assert!(
        r == bytes,
        "the raw reference ({} B) differs from the engine's codec-0 compaction output ({} B): \
         the reference's builder settings are not the engine's",
        r.len(),
        bytes.len()
    );
}

#[test]
fn the_reference_is_pinned() {
    let rev = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../vendor/simdlz/REVISION"),
    )
    .expect("vendor/simdlz/REVISION");
    assert!(
        rev.lines().any(|l| l.trim() == REVISION),
        "simdlz was bumped (REVISION {rev:?}): re-pin GOLDEN with the new revision"
    );
    let (pairs, a_end, b_end) = input();
    let dict = dictionary(&pairs, a_end);
    // The fixture's premises: every candidate packs (no skip mode), and the
    // keep rule keeps the dictionary under the smallest scaling.
    let mut enc = ValueEncoder::new().expect("encoder");
    let mut out = Vec::new();
    let mut failing = 0usize;
    for (_, v) in pairs.iter().filter(|(_, v)| v.len() > MIN) {
        out.clear();
        if enc.pack(v, Some(&dict), MIN, &mut out) == Packed::Raw {
            failing += 1;
        }
    }
    let cands = pairs.iter().filter(|(_, v)| v.len() > MIN).count();
    assert!(
        failing * 20 < cands,
        "fixture: {failing} of {cands} candidates do not pack"
    );
    let mut held: Vec<&[u8]> = Vec::new();
    let mut held_bytes = 0usize;
    for (_, v) in &pairs[b_end..] {
        if held_bytes + v.len() > compress::HELD_OUT_BYTES {
            break;
        }
        held_bytes += v.len();
        held.push(v);
    }
    let score = compress::score_dictionary(&mut enc, &dict, &held, MIN);
    let prefix_cands = candidate_bytes(&pairs[..b_end], MIN);
    let smallest = prefix_cands + score.held_out_raw;
    assert!(
        score.keep(dict.as_bytes().len(), smallest),
        "fixture: the keep rule keeps the dictionary scaled to {smallest} B: {score:?}"
    );
    eprintln!(
        "golden: {} entries, A ends at {a_end}, C starts at {b_end}; dictionary {} B; \
         held-out score {score:?}",
        pairs.len(),
        dict.as_bytes().len()
    );
    let (_, t, ents) = engine(Codec::None);
    let _ = t;
    let r = reference(&ents, FIXED, Some(&dict));
    let h = xxhash_rust::xxh3::xxh3_64(&r);
    eprintln!("golden: reference {} B, XXH3-64 {h:#018x}", r.len());
    bless_util::digest("ce_golden.rs", "GOLDEN", GOLDEN, h);
}

#[test]
fn the_compaction_output_is_the_golden_reference() {
    let (pairs, a_end, _) = input();
    let dict = dictionary(&pairs, a_end);
    let (_, t, ents) = engine(Codec::Simdlz);
    assert!(
        is_packed(&t) && t.footer.codec.dicts.len() == 1,
        "the compaction output is packed with one dictionary: {}",
        describe(std::slice::from_ref(&t))
    );
    assert_eq!(
        dict_bytes(&t, 1).as_deref(),
        Some(dict.as_bytes()),
        "the output's dictionary is train(the prefix's candidates)"
    );
    let r = reference(&ents, t.identity(), Some(&dict));
    let bytes = without_form(&t);
    let first_diff = r.iter().zip(&bytes).position(|(a, b)| a != b);
    assert!(
        r == bytes,
        "the compaction output ({} B) differs from the golden reference ({} B); first \
         difference at byte {first_diff:?} (page {:?})",
        bytes.len(),
        r.len(),
        first_diff.map(|d| d / 4096)
    );
}
