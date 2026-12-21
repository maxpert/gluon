//! Slice CE, C9b and C9e (design 06 §4.1-§4.4, §4.6, §3.1, §11.1, §I.4.1,
//! §I.4.4): compaction and flush write packed tables, through the engine.
//!
//! Every test reads the table files back (`ce_util::entries`: each entry's
//! kind and stored bytes) and checks them against the spec, under `Runs`
//! and `Interleaved { max_back: 4 }`. The clauses:
//!
//! - **Inputs (C9b):** a compaction whose inputs are packed with different
//!   dictionaries, raw, or mixed gives the entries of an uncompressed store
//!   (the same script with both codecs `None`): each source decodes, the
//!   builder encodes again under the output's own trained dictionary (a
//!   new `dict_id`, §4.6: no passthrough). The packed inputs are written
//!   through the CB builder hooks (`cc_util::repack`), so this test does
//!   not depend on the flush path.
//! - **Placement by stored length (§3.1, §4.2 step 4, §I.4.1 step 1):**
//!   every entry equals the prediction of `ce_util::predict` under the
//!   §4.4 skip model ([`check_exact`]): packed at or under `C` kind 2,
//!   above it kind 5; raw at or under `C` kind 0, above it kind 4; above
//!   65,536 B raw the large region (kind 3), whatever it would pack to.
//!   Edges: 512 B (not a candidate), 513 B, 65,536 B (packed), 65,537 B
//!   (large), keys of `FF` bytes. A table whose stored values all fit `C`
//!   has no out-of-line value at all. The cutoff is `inline_value_max`
//!   (§3.1 revision 5): a value stored in 600 B at `C` = 512 is kind 5.
//! - **`min_value_bytes` (§4.4 step 2):** the candidate floor, at 64 and at
//!   2,048.
//! - **Dictionaries (§4.3):** a table under 256 KiB of candidates gets
//!   slot 0 (and still packs); a 6 MiB table of compressible values keeps
//!   one dictionary (every packed entry slot 1, decoding with it; two
//!   tables of different data train different ones); a 6 MiB table of
//!   random values keeps none and is byte-identical to the table written
//!   with compression off; so is every all-incompressible table.
//! - **Skip mode (§4.4):** batch `k` (the candidates of group `k`) tries
//!   only every 8th candidate (index 0 always) exactly when fewer than 1
//!   in 16 of batch `k − 2`'s attempts passed; batches 0 and 1 never skip.
//! - **Determinism:** the same script twice writes identical bytes; every
//!   available `GLUON_SIMD` level writes the same tables (child
//!   processes of this binary, one per level).
//! - **Per-level codecs (§11.1 "Bottommost"):** `codec` for flushes and
//!   for compactions with something below their output, `bottommost_codec`
//!   for those with nothing below; a flush into an empty store uses
//!   `codec`.
//! - **Flush (C9e):** an L0 table of compressible values is packed (exact
//!   prediction under 256 KiB; a dictionary at 6 MiB) and reads back
//!   through `get`, `multi_get`, scans and `verify`; values at or under
//!   512 B, memtable reads and the WAL are unchanged (byte-identical to
//!   compression off).
//! - **`compact_all`** rewrites every table under the current codec, on
//!   and back off.
//! - **Model (differential):** seeded random ops, with the codec layer and
//!   the layout switched between opens, against a `BTreeMap`
//!   (`GLUON_CE_SEEDS`, default 3; `GLUON_CE_SEED` replays one).
//! - **Corruption:** a flipped byte anywhere in an engine-written packed
//!   table with a dictionary, or a truncated file, gives `Err` or the
//!   model's value, never a panic or a wrong value.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ce_write`.

mod audit_util;
mod cc_util;
mod cd_util;
mod ce_util;
mod verify_util;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use gluon_storage::compress::Codec;
use gluon_storage::db::ValueLayout;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::page::{KeyPageView, ValueKind};
use gluon_storage::{Db, Options, WriteBatch};

use cc_util::{RepackSpec, Twin, install_tables, repack};
use ce_util::*;
use verify_util::TableInfo;

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

fn model_of(pairs: &[(Vec<u8>, Vec<u8>)]) -> BTreeMap<Vec<u8>, Vec<u8>> {
    pairs.iter().cloned().collect()
}

/// The groups (key pages) of `t`, in order, as entry counts.
fn group_sizes(t: &TableInfo) -> Vec<usize> {
    cc_util::key_pages(t)
        .into_iter()
        .map(|p| {
            let page = t.page(p);
            KeyPageView::trusted(&page, p, gluon_simd::kernels()).len()
        })
        .collect()
}

/// What [`check_exact`] found: how often the skip rule decided a value.
#[derive(Debug, Default, Clone, Copy)]
struct SkipCount {
    /// Batches in skip mode.
    skip_batches: usize,
    /// Candidates that pack but were stored raw because their batch was
    /// in skip mode and they were not tried.
    skipped_packable: usize,
    /// Candidates tried at index 0 of a skip-mode batch that packed.
    tried_in_skip: usize,
}

/// §4.4 on a slot-0 table `t` whose entries hold `values` (one version per
/// key): for each group in order, its batch is its candidates (above
/// `min`); batch `k` is in skip mode when `k >= 2` and fewer than 1 in 16
/// of batch `k − 2`'s attempts passed; in skip mode only candidates
/// `0, 8, 16, ..` are tried; a tried candidate is stored packed when it
/// packs with no dictionary, else raw. Each entry must then equal
/// `predict` (packed) or its raw placement, byte for byte.
fn check_exact(
    fs: &Arc<dyn Fs>,
    t: &TableInfo,
    values: &BTreeMap<Vec<u8>, Vec<u8>>,
    min: usize,
    c: u32,
    what: &str,
) -> SkipCount {
    assert!(
        t.footer.codec.dicts.is_empty(),
        "{what}: test bug: check_exact is for slot-0 tables: {}",
        describe(std::slice::from_ref(t))
    );
    let ents = entries(fs, t, what);
    let sizes = group_sizes(t);
    assert_eq!(
        sizes.iter().sum::<usize>(),
        ents.len(),
        "{what}: the key pages' entry counts against the table's entries ({sizes:?})"
    );
    let mut sc = SkipCount::default();
    let (mut att, mut pass): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
    let mut at = 0usize;
    let mut packed_raw = 0u64;
    for (k, &n) in sizes.iter().enumerate() {
        let skip = k >= 2 && att[k - 2] > 0 && 16 * pass[k - 2] < att[k - 2];
        sc.skip_batches += usize::from(skip);
        let (mut a, mut p, mut ci) = (0usize, 0usize, 0usize);
        for e in &ents[at..at + n] {
            let v = values.get(&e.key).unwrap_or_else(|| {
                panic!(
                    "{what}: table {}: an unknown key {}",
                    t.name,
                    cc_util::show(&e.key)
                )
            });
            let candidate = v.len() > min && v.len() <= MAX_RAW;
            let tried = candidate && (!skip || ci.is_multiple_of(8));
            if candidate {
                ci += 1;
            }
            let (want_kind, want_bytes) = if tried {
                a += 1;
                let (kd, b) = predict(v, None, min, c);
                if matches!(kd, ValueKind::PackedValue | ValueKind::PackedRun) {
                    p += 1;
                    if skip {
                        sc.tried_in_skip += 1;
                    }
                }
                (kd, b)
            } else {
                if candidate && packs(v, min) {
                    sc.skipped_packable += 1;
                }
                let kd = if v.len() > MAX_RAW {
                    ValueKind::Large
                } else if v.len() <= c as usize {
                    ValueKind::Inline
                } else {
                    ValueKind::Run
                };
                (kd, v.clone())
            };
            if matches!(want_kind, ValueKind::PackedValue | ValueKind::PackedRun) {
                packed_raw += v.len() as u64;
            }
            assert!(
                e.kind == want_kind && e.bytes == want_bytes,
                "{what}: table {} group {k} (skip mode {skip}): {} ({} B raw) is kind {:?} \
                 with {} stored B; want kind {:?} with {} B",
                t.name,
                cc_util::show(&e.key),
                v.len(),
                e.kind,
                e.bytes.len(),
                want_kind,
                want_bytes.len()
            );
            assert_eq!(
                e.dict, 0,
                "{what}: a slot-0 table's entry names slot {}",
                e.dict
            );
        }
        att.push(a);
        pass.push(p);
        at += n;
    }
    assert_eq!(
        t.footer.codec.packed_raw_bytes, packed_raw,
        "{what}: table {}: packed_raw_bytes (F16)",
        t.name
    );
    assert_eq!(
        t.footer.codec.codec_mask,
        if packed_raw > 0 { 0b10 } else { 0 },
        "{what}: table {}: codec_mask",
        t.name
    );
    sc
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

// ───────────────────────────── the inputs (C9b) ─────────────────────────────

/// Three batches of about 2.2 MiB of compressible values (keys `i ≡ b`
/// mod 3), the last overwriting one key in 7 of the first.
fn input_batches() -> Vec<Pairs> {
    let mut r = SimRng::new(0xCE_1290);
    let mut out = vec![Vec::new(), Vec::new(), Vec::new()];
    for i in 0..3_300u64 {
        let n = 1_200 + r.below(1_600) as usize;
        let v = if i % 10 == 4 {
            noise(&mut r, n)
        } else {
            text(&mut r, n)
        };
        out[(i % 3) as usize].push((key(i), v));
    }
    for i in (0..3_300u64).step_by(7).filter(|i| i % 3 == 0) {
        let n = 900 + r.below(900) as usize;
        out[2].push((key(i), text(&mut r, n)));
    }
    for b in &mut out {
        b.sort();
    }
    out
}

#[derive(Debug, Clone, Copy)]
enum Inputs {
    /// Every input packed, each with its own dictionary.
    Packed,
    /// One with a dictionary, one slot 0, one raw.
    Mixed,
    /// Every input raw.
    Raw,
}

/// §4.6, §I.4.4: a compaction decodes every packed input and encodes
/// again for its output's own dictionary; the entries are those of the
/// uncompressed store.
#[test]
fn compaction_of_packed_raw_and_mixed_inputs_gives_the_uncompressed_entries() {
    let batches = input_batches();
    for layout in layouts() {
        // The uncompressed store: the same script, codecs off.
        let what = format!("{}: uncompressed", lname(layout));
        let ufs = flush_then_compact(&batches, &off(layout), &off(layout), &what);
        let ua = verify_util::arc(&ufs);
        let want: Vec<_> = tables(&ufs)
            .iter()
            .flat_map(|t| logical(&ua, t, &what))
            .collect();
        for inputs in [Inputs::Packed, Inputs::Mixed, Inputs::Raw] {
            let what = format!("{}: {inputs:?} inputs", lname(layout));
            let fs = SimFs::new();
            let db = open(&fs, &off(layout), &what);
            for b in &batches {
                put_all(&db, b, &what);
                db.flush().unwrap();
            }
            db.close().unwrap();
            // Rewrite the inputs through the CB hooks.
            let l0 = tables(&fs);
            assert_eq!(
                l0.len(),
                3,
                "{what}: fixture: three L0 tables: {}",
                describe(&l0)
            );
            let srcs: Vec<Vec<u8>> = (0..3)
                .map(|i| cd_util::dict_of(30_000, 0xCE00 + i))
                .collect();
            let none = BTreeMap::new();
            let mut rps = Vec::new();
            for (i, t) in l0.iter().enumerate() {
                let dict = match (inputs, i) {
                    (Inputs::Raw, _) | (Inputs::Mixed, 2) => continue,
                    (Inputs::Mixed, 1) => None,
                    _ => Some(&srcs[i][..]),
                };
                rps.push(repack(
                    &fs,
                    t,
                    &RepackSpec {
                        layout,
                        dict_source: dict,
                        plants: &[],
                        forced: &none,
                        twin: Twin::Packed,
                    },
                    &what,
                ));
            }
            install_tables(&fs, &rps.iter().collect::<Vec<_>>());
            let in_ids: BTreeSet<u64> = tables(&fs)
                .iter()
                .flat_map(|t| t.footer.codec.dicts.iter().map(|d| d.dict_id))
                .collect();
            match inputs {
                Inputs::Packed => assert_eq!(in_ids.len(), 3, "{what}: fixture: 3 dictionaries"),
                Inputs::Mixed => assert_eq!(in_ids.len(), 1, "{what}: fixture: 1 dictionary"),
                Inputs::Raw => assert!(in_ids.is_empty(), "{what}: fixture: raw"),
            }
            // Compact under compression on.
            let db = open(&fs, &on(layout), &what);
            db.compact_all()
                .unwrap_or_else(|e| panic!("{what}: compact_all: {e}"));
            db.close().unwrap();
            let outs = tables(&fs);
            let a = verify_util::arc(&fs);
            for t in &outs {
                assert!(
                    is_packed(t) && t.footer.codec.dicts.len() == 1,
                    "{what}: every output is packed with its own dictionary: {}",
                    describe(&outs)
                );
                assert!(
                    !in_ids.contains(&t.footer.codec.dicts[0].dict_id),
                    "{what}: output {} reuses an input's dictionary (§4.6: each output \
                     trains its own)",
                    t.name
                );
                for e in entries(&a, t, &what).iter().filter(|e| e.packed()) {
                    assert_eq!(e.dict, 1, "{what}: {}: packed entry slot", t.name);
                }
            }
            let got: Vec<_> = outs.iter().flat_map(|t| logical(&a, t, &what)).collect();
            assert!(
                got == want,
                "{what}: the compaction's entries differ from the uncompressed store's ({} \
                 against {} entries)",
                got.len(),
                want.len()
            );
            let db = open(&fs, &on(layout), &what);
            let scan = cd_util::scan_all(&db).unwrap_or_else(|e| panic!("{what}: scan: {e}"));
            let model: Vec<_> = want
                .iter()
                .filter_map(|(k, _, v)| v.clone().map(|v| (k.clone(), v)))
                .collect();
            assert!(
                scan == model,
                "{what}: the scan differs from the uncompressed store"
            );
            db.close().unwrap();
        }
    }
}

// ───────────────────────────── placement (C9b, C9e) ─────────────────────────────

const FF16: [u8; 16] = [0xFF; 16];

/// Entries with every placement and its edges, under 256 KiB of
/// candidates (slot 0), at least 3 in 8 packing in every run of 8 (no
/// skip mode): see the module docs.
fn placement_pairs() -> Pairs {
    let mut r = SimRng::new(0xCE_9B01);
    let mut v: Pairs = Vec::new();
    for i in 0..64u64 {
        let val = match i % 8 {
            0 | 7 => {
                let n = 1_100 + r.below(700) as usize;
                text(&mut r, n)
            }
            1 => {
                let n = 3_000 + r.below(3_000) as usize;
                text(&mut r, n)
            }
            2 => {
                let n = 600 + r.below(400) as usize;
                noise(&mut r, n)
            }
            3 => {
                let n = 1_100 + r.below(1_900) as usize;
                noise(&mut r, n)
            }
            4 => {
                let n = 10 + r.below(90) as usize;
                text(&mut r, n)
            }
            5 => text(&mut r, MIN),
            _ => text(&mut r, MIN + 1),
        };
        v.push((key(i), val));
    }
    v.push((key(1_000), text(&mut r, MAX_RAW)));
    v.push((key(1_001), text(&mut r, MAX_RAW + 1)));
    v.push((FF16.to_vec(), text(&mut SimRng::new(0xFF), 9_000)));
    v.push((vec![0xFF; 40], text(&mut SimRng::new(0xFE), 1_400)));
    v.sort();
    v
}

/// The edges of `placement_pairs`, by key, and the kind each must have.
fn edges(pairs: &Pairs) -> Vec<(Vec<u8>, ValueKind)> {
    let by_len = |n: usize| {
        pairs
            .iter()
            .find(|(_, v)| v.len() == n)
            .map(|(k, _)| k.clone())
            .expect("fixture: an edge value")
    };
    vec![
        (by_len(MIN), ValueKind::Inline),
        (by_len(MIN + 1), ValueKind::PackedValue),
        (by_len(MAX_RAW), ValueKind::PackedRun),
        (by_len(MAX_RAW + 1), ValueKind::Large),
        (FF16.to_vec(), ValueKind::PackedRun),
        (vec![0xFF; 40], ValueKind::PackedValue),
    ]
}

fn check_placement(fs: &SimFs, t: &TableInfo, pairs: &Pairs, what: &str) {
    let a = verify_util::arc(fs);
    assert!(
        is_packed(t) && t.footer.codec.dicts.is_empty(),
        "{what}: a packed table with no dictionary (under 256 KiB of candidates): {}",
        describe(std::slice::from_ref(t))
    );
    let sc = check_exact(&a, t, &model_of(pairs), MIN, C, what);
    assert_eq!(sc.skip_batches, 0, "{what}: fixture: no batch in skip mode");
    let ents = entries(&a, t, what);
    for (k, want) in edges(pairs) {
        let e = ents.iter().find(|e| e.key == k).expect("edge entry");
        assert_eq!(
            e.kind,
            want,
            "{what}: edge {} ({:?})",
            cc_util::show(&k),
            want
        );
    }
    for kd in [
        ValueKind::Inline,
        ValueKind::PackedValue,
        ValueKind::Run,
        ValueKind::PackedRun,
        ValueKind::Large,
    ] {
        assert!(
            ents.iter().any(|e| e.kind == kd),
            "{what}: fixture: a kind {kd:?} entry"
        );
    }
    let db = open(fs, &on(cc_util::ilv4()), what);
    for (k, v) in pairs {
        cc_util::check_get(&db, k, Some(v), false, what);
    }
    db.close().unwrap();
}

/// C9b: a compaction places every value by its stored length.
#[test]
fn compaction_places_every_value_by_its_stored_length() {
    let pairs = placement_pairs();
    assert!(
        candidate_bytes(&pairs, MIN) < 256 << 10,
        "fixture: under 256 KiB of candidates"
    );
    for layout in layouts() {
        let what = format!("{}: compaction", lname(layout));
        let fs = flush_then_compact(
            std::slice::from_ref(&pairs),
            &off(layout),
            &on(layout),
            &what,
        );
        let t = only_table(&fs, 1, &what);
        check_placement(&fs, &t, &pairs, &what);
    }
}

/// C9e: a flush places every value the same way.
#[test]
fn flush_places_every_value_by_its_stored_length() {
    let pairs = placement_pairs();
    for layout in layouts() {
        let what = format!("{}: flush", lname(layout));
        let fs = flushed(&pairs, &on(layout), &what);
        let t = only_table(&fs, 0, &what);
        check_placement(&fs, &t, &pairs, &what);
    }
}

/// C9b: "a table whose stored values all fit the cutoff has no
/// out-of-line value": values of 1,100-1,800 B raw (above `C`) that pack
/// to at most `C`, and short ones: no run or stream page, no large region,
/// `run_value_bytes` 0. A builder that placed by raw length would put
/// every packed value out of line.
#[test]
fn stored_values_that_fit_the_cutoff_leave_no_out_of_line_value() {
    let mut r = SimRng::new(0xCE_9B02);
    let pairs: Pairs = (0..150u64)
        .map(|i| {
            let n = if i % 3 == 2 {
                10 + r.below(90) as usize
            } else {
                1_100 + r.below(700) as usize
            };
            (key(i), text(&mut r, n))
        })
        .collect();
    for (k, v) in &pairs {
        let (kd, _) = predict(v, None, MIN, C);
        assert!(
            matches!(kd, ValueKind::PackedValue | ValueKind::Inline),
            "fixture: {} ({} B) must be stored within C, got {kd:?}",
            cc_util::show(k),
            v.len()
        );
    }
    for layout in layouts() {
        let what = format!("{}: all within C", lname(layout));
        let fs = flush_then_compact(
            std::slice::from_ref(&pairs),
            &off(layout),
            &on(layout),
            &what,
        );
        let t = only_table(&fs, 1, &what);
        let f = &t.footer;
        assert!(
            is_packed(&t)
                && f.group_pages == f.key_pages
                && f.run_value_bytes == 0
                && f.large_pages == 0,
            "{what}: no out-of-line value: group_pages {} key_pages {} run_value_bytes {} \
             large_pages {}, codec_mask {:#b}",
            f.group_pages,
            f.key_pages,
            f.run_value_bytes,
            f.large_pages,
            f.codec.codec_mask
        );
        let a = verify_util::arc(&fs);
        check_exact(&a, &t, &model_of(&pairs), MIN, C, &what);
    }
}

/// §3.1 (revision 5): the cutoff is `inline_value_max` with compression on
/// too (revision 4's `L` = 2,048 for compressed tables is withdrawn): at
/// `C` = 512 a value stored in 513..=2,048 B is out of line (kind 5).
#[test]
fn the_cutoff_is_inline_value_max_with_compression_on() {
    let mut r = SimRng::new(0xCE_9B03);
    let pairs: Pairs = (0..40u64)
        .map(|i| {
            let n = 3_000 + r.below(1_000) as usize;
            (key(i), text(&mut r, n))
        })
        .collect();
    let mut o = on(ValueLayout::Runs);
    o.inline_value_max = 512;
    let mut stored_mid = 0;
    for (_, v) in &pairs {
        let (kd, b) = predict(v, None, MIN, 512);
        if (513..=2_048).contains(&b.len()) {
            assert_eq!(kd, ValueKind::PackedRun);
            stored_mid += 1;
        }
    }
    assert!(
        stored_mid >= 10,
        "fixture: values stored in 513..=2,048 B ({stored_mid})"
    );
    let what = "C 512";
    let mut w = o.clone();
    w.compression.codec = Codec::None;
    let fs = flush_then_compact(std::slice::from_ref(&pairs), &w, &o, what);
    let t = only_table(&fs, 1, what);
    check_exact(
        &verify_util::arc(&fs),
        &t,
        &model_of(&pairs),
        MIN,
        512,
        what,
    );
}

/// §4.4 step 2: `min_value_bytes` is the candidate floor: raw at or under
/// it, a candidate above it (at 64 and at 2,048).
///
/// The just-above-the-floor values are a 32-byte random unit repeated to
/// `min + 1 ..= min + 64` B: simdlz matches no closer than 32 B back
/// (`MIN_OFF`) and a sequence block carries about 52 B of header and
/// tail pad, so no value of 65 B can pass the 12.5% gate (stored at most
/// 57 B), and the oracle (`ce_util::packs`) picks the ones that pack: at
/// 64 those of about 97 B and up; at 2,048 all of them. Half the values of
/// exactly `min` B are the same unit, which at 2,048 packs one byte under
/// the floor (so only the floor keeps them raw); at 64 no 64 B value can
/// pass the gate, so that half is only the edge itself.
#[test]
fn min_value_bytes_is_the_candidate_floor() {
    let unit = |r: &mut SimRng, n: usize| -> Vec<u8> {
        let u = noise(r, 32);
        u.iter().copied().cycle().take(n).collect()
    };
    for min in [64usize, 2_048] {
        let mut r = SimRng::new(0xCE_9B04 ^ min as u64);
        let mut pairs: Pairs = Vec::new();
        for i in 0..60u64 {
            let v = match i % 4 {
                0 if i % 8 == 0 => text(&mut r, min),
                0 => unit(&mut r, min),
                1 => {
                    let n = min + 1 + r.below(64) as usize;
                    unit(&mut r, n)
                }
                2 => {
                    let n = min + 1 + r.below(2_000) as usize;
                    text(&mut r, n)
                }
                _ => {
                    let n = 10 + r.below(50) as usize;
                    text(&mut r, n)
                }
            };
            pairs.push((key(i), v));
        }
        let what = format!("min_value_bytes {min}");
        // The fixture's premises (the oracle): some values just above the
        // floor pack; at 2,048 the at-floor units would pack under a lower
        // floor.
        let edge = |v: &[u8]| v.len() > min && v.len() <= min + 64;
        let edge_packs = pairs
            .iter()
            .filter(|(_, v)| edge(v) && packs(v, min))
            .count();
        assert!(
            edge_packs >= 2,
            "{what}: fixture: values of {}..={} B that pack ({edge_packs})",
            min + 1,
            min + 64
        );
        if min == 2_048 {
            assert!(
                pairs
                    .iter()
                    .any(|(_, v)| v.len() == min && packs(v, min - 1)),
                "{what}: fixture: an at-floor value packs one byte under the floor"
            );
        }
        let mut o = on(ValueLayout::Runs);
        o.compression.min_value_bytes = min as u32;
        let mut w = o.clone();
        w.compression.codec = Codec::None;
        let fs = flush_then_compact(std::slice::from_ref(&pairs), &w, &o, &what);
        let t = only_table(&fs, 1, &what);
        let a = verify_util::arc(&fs);
        check_exact(&a, &t, &model_of(&pairs), min, C, &what);
        let ents = entries(&a, &t, &what);
        let len_of = |key: &[u8]| pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v.len());
        let at_min = ents
            .iter()
            .filter(|e| len_of(&e.key) == Some(min))
            .collect::<Vec<_>>();
        assert!(
            !at_min.is_empty() && at_min.iter().all(|e| !e.packed()),
            "{what}: a value of exactly {min} B is never packed"
        );
        assert!(
            ents.iter()
                .all(|e| !e.packed() || len_of(&e.key).is_some_and(|n| n > min)),
            "{what}: no value at or under {min} B is packed"
        );
        let edge_packed = ents
            .iter()
            .filter(|e| e.packed() && len_of(&e.key).is_some_and(|n| n > min && n <= min + 64))
            .count();
        // Exactly which ones is `check_exact`'s (the skip model); here:
        // values just above the floor are candidates.
        assert!(
            edge_packed >= 1,
            "{what}: some value of {}..={} B is packed ({edge_packs} pack by the oracle)",
            min + 1,
            min + 64
        );
    }
}

// ───────────────────────────── dictionaries (§4.3) ─────────────────────────────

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

/// Every packed entry of `t` is slot 1 and decodes, with `t`'s
/// dictionary, to `values`; every other entry is its raw value.
fn check_dict_table(fs: &SimFs, t: &TableInfo, values: &BTreeMap<Vec<u8>, Vec<u8>>, what: &str) {
    let a = verify_util::arc(fs);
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
    let mut packed = 0;
    for e in entries(&a, t, what) {
        let want = &values[&e.key];
        if e.packed() {
            packed += 1;
            assert_eq!(
                e.dict,
                1,
                "{what}: {} names slot {}",
                cc_util::show(&e.key),
                e.dict
            );
            assert!(
                &decode(t, &e, what) == want,
                "{what}: {} decodes wrong",
                cc_util::show(&e.key)
            );
            let s = e.bytes.len();
            assert_eq!(
                e.kind == ValueKind::PackedValue,
                s <= C as usize,
                "{what}: {} stored in {s} B is {:?}",
                cc_util::show(&e.key),
                e.kind
            );
        } else {
            assert!(
                &e.bytes == want,
                "{what}: {} raw bytes",
                cc_util::show(&e.key)
            );
        }
    }
    assert!(packed > 2_000, "{what}: most values packed ({packed})");
}

/// §4.3 "Small tables": under 256 KiB of candidates, no dictionary (slot
/// 0); the candidates are still packed. 250 KiB of candidates, by
/// compaction and by flush.
#[test]
fn a_table_under_256_kib_of_candidates_gets_slot_0() {
    let mut r = SimRng::new(0xCE_D100);
    let mut pairs: Pairs = Vec::new();
    let mut cand = 0usize;
    let mut i = 0u64;
    while cand + 2_600 < 250 << 10 {
        let n = 1_100 + r.below(1_500) as usize;
        cand += n;
        pairs.push((key(i), text(&mut r, n)));
        pairs.push((key(i + 1), text(&mut r, 40)));
        i += 2;
    }
    assert!(candidate_bytes(&pairs, MIN) < 256 << 10);
    for layout in layouts() {
        let what = format!("{}: 250 KiB, compaction", lname(layout));
        let fs = flush_then_compact(
            std::slice::from_ref(&pairs),
            &off(layout),
            &on(layout),
            &what,
        );
        let t = only_table(&fs, 1, &what);
        assert!(is_packed(&t), "{what}: packed with no dictionary");
        check_exact(&verify_util::arc(&fs), &t, &model_of(&pairs), MIN, C, &what);
        let what = format!("{}: 250 KiB, flush", lname(layout));
        let fs = flushed(&pairs, &on(layout), &what);
        let t = only_table(&fs, 0, &what);
        check_exact(&verify_util::arc(&fs), &t, &model_of(&pairs), MIN, C, &what);
    }
}

/// §4.3: a 6 MiB table of compressible values keeps one dictionary, by
/// compaction and by flush; two tables of different data train different
/// dictionaries (per-table training, R7).
#[test]
fn a_large_compressible_table_keeps_its_own_dictionary() {
    let (a, b) = (big_pairs(0xCE_D101), big_pairs(0xCE_D102));
    let ma = model_of(&a);
    for layout in layouts() {
        let what = format!("{}: 6 MiB, compaction", lname(layout));
        let fs = flush_then_compact(std::slice::from_ref(&a), &off(layout), &on(layout), &what);
        let t = only_table(&fs, 1, &what);
        check_dict_table(&fs, &t, &ma, &what);
        let id_a = t.footer.codec.dicts[0].dict_id;
        let what = format!("{}: 6 MiB, flush", lname(layout));
        let fs = flushed(&b, &on(layout), &what);
        let t = only_table(&fs, 0, &what);
        check_dict_table(&fs, &t, &model_of(&b), &what);
        assert_ne!(
            t.footer.codec.dicts[0].dict_id, id_a,
            "{what}: two tables of different data, one dictionary"
        );
    }
}

/// §4.3 keep rule (I1: kept on 0 of 24 random tables) and "all-incompressible
/// input gives a table byte-identical to compression off": 6 MiB of random
/// values (training runs, the keep rule refuses) and a small table of
/// random candidates (no training): each table file equals, byte for
/// byte, the one written by the same script with both codecs `None`.
#[test]
fn random_values_keep_no_dictionary_and_write_the_compression_off_bytes() {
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
    for layout in layouts() {
        for (name, pairs) in [("6 MiB random", &big), ("small random", &small)] {
            let what = format!("{}: {name}", lname(layout));
            let on_c = flush_then_compact(
                std::slice::from_ref(pairs),
                &off(layout),
                &on(layout),
                &what,
            );
            let off_c = flush_then_compact(
                std::slice::from_ref(pairs),
                &off(layout),
                &off(layout),
                &what,
            );
            let t = only_table(&on_c, 1, &what);
            assert!(
                t.footer.codec.dicts.is_empty() && t.footer.codec.codec_mask == 0,
                "{what}: no dictionary, nothing packed: {}",
                describe(std::slice::from_ref(&t))
            );
            assert_eq!(
                digests(&on_c),
                digests(&off_c),
                "{what}: compaction output against compression off"
            );
            let on_f = flushed(pairs, &on(layout), &what);
            let off_f = flushed(pairs, &off(layout), &what);
            assert_eq!(
                digests(&on_f),
                digests(&off_f),
                "{what}: flushed table against compression off"
            );
        }
    }
}

// ───────────────────────────── skip mode (§4.4) ─────────────────────────────

/// Inline values (`C` = 2,048) of 600-900 B, so key pages hold a few
/// candidates each: 60 random, 80 compressible, 60 random, 80
/// compressible; under 256 KiB of candidates (slot 0).
fn skip_pairs() -> Pairs {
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

fn check_skip(fs: &SimFs, level: usize, pairs: &Pairs, what: &str) {
    let t = only_table(fs, level, what);
    let sc = check_exact(
        &verify_util::arc(fs),
        &t,
        &model_of(pairs),
        MIN,
        2_048,
        what,
    );
    eprintln!("{what}: {sc:?}");
    assert!(
        sc.skip_batches >= 2 && sc.skipped_packable >= 1 && sc.tried_in_skip >= 1,
        "{what}: fixture: the table has skip-mode batches that skipped a packable value \
         and packed their index 0: {sc:?}"
    );
}

/// §4.4: skip mode per batch, by compaction and by flush.
#[test]
fn skip_mode_follows_the_batch_two_back() {
    let pairs = skip_pairs();
    assert!(candidate_bytes(&pairs, MIN) < 256 << 10);
    for layout in layouts() {
        let mut o = on(layout);
        o.inline_value_max = 2_048;
        let mut w = o.clone();
        w.compression.codec = Codec::None;
        let what = format!("{}: skip, compaction", lname(layout));
        check_skip(
            &flush_then_compact(std::slice::from_ref(&pairs), &w, &o, &what),
            1,
            &pairs,
            &what,
        );
        let what = format!("{}: skip, flush", lname(layout));
        check_skip(&flushed(&pairs, &o, &what), 0, &pairs, &what);
    }
}

// ───────────────────────────── determinism ─────────────────────────────

/// Two flushes (one with a dictionary, one in skip mode) and a
/// `compact_all`, all under compression on.
fn determinism_script() -> BTreeMap<String, u64> {
    let mut o = on(cc_util::ilv4());
    o.inline_value_max = 2_048;
    let mut big = big_pairs(0xCE_DE01);
    for (k, _) in &mut big {
        k.insert(0, b'b');
    }
    let fs = SimFs::new();
    let db = open(&fs, &o, "determinism");
    put_all(&db, &big, "determinism");
    db.flush().unwrap();
    put_all(&db, &skip_pairs(), "determinism");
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

// ───────────────────────────── per-level codecs (§11.1) ─────────────────────────────

/// The three layers of R18.
fn layer(name: &str, codec: Codec, bottom: Option<Codec>) -> (String, Options) {
    let mut o = on(ValueLayout::Runs);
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

/// §11.1 "Bottommost": a table is written with `bottommost_codec` exactly
/// when its writer is a compaction whose output level has no table below
/// it; a flush always uses `codec`, even into an empty store.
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

// ───────────────────────────── flush (C9e) ─────────────────────────────

/// C9e: an L0 table of compressible values above 512 B is packed, inline
/// where the stored length fits the cutoff, and reads back through CD's
/// get, `multi_get`, scans and `verify`.
#[test]
fn a_flushed_table_of_compressible_values_is_packed_and_reads_back() {
    let pairs = big_pairs(0xCE_9E01);
    let model = model_of(&pairs);
    for layout in layouts() {
        let what = format!("{}: flush", lname(layout));
        let fs = flushed(&pairs, &on(layout), &what);
        let t = only_table(&fs, 0, &what);
        check_dict_table(&fs, &t, &model, &what);
        let a = verify_util::arc(&fs);
        let ents = entries(&a, &t, &what);
        assert!(
            ents.iter().any(|e| e.kind == ValueKind::PackedValue),
            "{what}: some value inline packed (kind 2)"
        );
        let db = open(&fs, &on(layout), &what);
        for (k, v) in &pairs {
            cc_util::check_get(&db, k, Some(v), false, &what);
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
}

/// C9e: "values ≤ 512 B and memtable reads unchanged": the memtables,
/// frozen runs and the WAL stay raw (§4.1), so the WAL is byte-identical
/// to compression off, reads before the flush answer the model, and a
/// table of values at or under 512 B is byte-identical to compression
/// off.
#[test]
fn small_values_and_memtable_reads_are_unchanged() {
    let mut r = SimRng::new(0xCE_9E02);
    let mut pairs: Pairs = (0..2_000u64)
        .map(|i| {
            let n = 1 + r.below(MIN as u64) as usize;
            (key(i), text(&mut r, n))
        })
        .collect();
    pairs.push((key(9_999), text(&mut r, MIN)));
    pairs.sort();
    let big = big_pairs(0xCE_9E03);
    for layout in layouts() {
        let mut stores = Vec::new();
        for o in [on(layout), off(layout)] {
            let what = format!("{}: codec {:?}", lname(layout), o.compression.codec);
            let fs = SimFs::new();
            let db = open(&fs, &o, &what);
            put_all(&db, &pairs, &what);
            let mut bigger = big.clone();
            for (k, _) in &mut bigger {
                k.insert(0, b'z');
            }
            put_all(&db, &bigger, &what);
            let mut want = pairs.clone();
            want.extend(bigger.iter().cloned());
            want.sort();
            let scan = cd_util::scan_all(&db).unwrap_or_else(|e| panic!("{what}: scan: {e}"));
            assert!(scan == want, "{what}: a memtable scan");
            for (k, v) in want.iter().step_by(37) {
                cc_util::check_get(&db, k, Some(v), false, &what);
            }
            let wal = verify_util::live_segments(&verify_util::arc(&fs), verify_util::dir());
            db.close().unwrap();
            stores.push(wal);
        }
        assert!(
            stores[0] == stores[1],
            "{}: the WAL with compression on differs from compression off",
            lname(layout)
        );
        let what = format!("{}: values ≤ 512 B", lname(layout));
        assert_eq!(
            digests(&flushed(&pairs, &on(layout), &what)),
            digests(&flushed(&pairs, &off(layout), &what)),
            "{what}: a table of values at or under 512 B against compression off"
        );
    }
}

// ───────────────────────────── compact_all ─────────────────────────────

/// `compact_all` rewrites every table under the current settings (§11.1
/// "Readers need none of the writer options"): on, then back off.
#[test]
fn compact_all_converts_every_table_to_the_current_codec() {
    for layout in layouts() {
        let what = lname(layout);
        let fs = SimFs::new();
        let a = level_pairs(0xCE_CA01, 600, 0);
        let b = level_pairs(0xCE_CA02, 600, 600);
        let db = open(&fs, &off(layout), &what);
        put_all(&db, &a, &what);
        db.flush().unwrap();
        db.close().unwrap();
        let db = open(&fs, &on(layout), &what);
        put_all(&db, &b, &what);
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
        let db = open(&fs, &off(layout), &what);
        db.put(&key(99_999), b"one more").unwrap();
        db.compact_all().unwrap();
        want.push((key(99_999), b"one more".to_vec()));
        want.sort();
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
}

// ───────────────────────────── the model (differential) ─────────────────────────────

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
    let layout = if r.chance(1, 2) {
        ValueLayout::Runs
    } else {
        cc_util::ilv4()
    };
    let mut o = on(layout);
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

/// Seeded random ops against a `BTreeMap`, with the codec layer and the
/// layout switched at every reopen; a burst of 5 MiB now and then gives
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
            let ctx = format!(
                "seed {seed} cycle {cycle} ({:?}, {:?})",
                o.value_layout, o.compression
            );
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
/// dictionary (key pages, value pages, the dictionary region, filter,
/// index, footer), or a truncated file: every read is the model's value or
/// an `Err`, never a panic and never a wrong value; `verify` returns.
#[test]
fn a_flipped_or_truncated_byte_of_an_engine_written_packed_table_is_an_error() {
    let pairs = big_pairs(0xCE_C0DE);
    let model = model_of(&pairs);
    for layout in layouts() {
        let what = format!("{}: corrupt", lname(layout));
        let base = flushed(&pairs, &on(layout), &what);
        let t = only_table(&base, 0, &what);
        assert!(
            is_packed(&t) && !t.footer.codec.dicts.is_empty(),
            "{what}: fixture: a packed table with a dictionary: {}",
            describe(std::slice::from_ref(&t))
        );
        let len = t.bytes.len();
        let dict_at = t.footer.codec.dict_first as usize * gluon_storage::page::PAGE_SIZE;
        let sample: Vec<&(Vec<u8>, Vec<u8>)> = pairs.iter().step_by(23).collect();
        for_each_seed(&what, 12, |seed| {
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
            let db = match cc_util::no_panic(|| {
                Db::open(verify_util::arc(&fs), verify_util::dir(), on(layout))
            }) {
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
}
