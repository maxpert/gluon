//! Tests named by the canaries (`tests/getcpu_canary.rs`) and run by the
//! `getcpu_*` test files. Each panics on failure.
//!
//! | Canary | Named tests |
//! |---|---|
//! | `AdmitBeforeVerify` | [`a_bad_key_page_read_alone_is_never_resident`] |
//! | `SpareSkipsUniqueness` | [`cold_gets_through_recycled_frames_match_the_model`]; [`engine_gets_through_evicted_frames_match_the_model`] |
//! | `TagPassSkipsLastLane` | [`tag_pass_matches_tag_of_key_hash`]; [`a_flipped_tag_of_any_entry_is_corruption`] |

use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::Error;
use gluon_storage::fs::SimRng;
use gluon_storage::key::{MAX_SEQ, key_hash, tag};
use gluon_storage::page::testing::{tag_pass, test_check};
use gluon_storage::table2::PAGE_SIZE;

use super::*;
use crate::g3c_util;
use crate::g4_util::{self, PAGE_COST, Region, Rng, Store, all_inline, quarter_runs};
use crate::g5_util::{
    Entry, Fixture, G5Cache, config, inline_only, key16, ok_or_corruption, run_get, show,
    small_runs, val, want_of,
};

// ---------------------------------------------------------------------------
// AdmitBeforeVerify

/// A key page read alone (an inline-only table: every group's run is 0)
/// with a bad byte, unresealed (the checksum) or resealed (a tag, the rules past
/// it): every `get` of a key on it is `Corruption`, twice, and the page is
/// never resident; nothing is admitted.
pub fn a_bad_key_page_read_alone_is_never_resident() {
    let base = inline_only();
    let o = base.geo.groups() / 2;
    let p = base.geo.page[o as usize];
    assert_reseal_is_identity(&base, p);
    let n = key_hdr(&base.bytes[p as usize * PAGE_SIZE..]).n;
    let flips = [
        Flip {
            region: "header (n)".into(),
            at: 0x04,
            mask: 0x01,
            resealed: false,
        },
        Flip {
            region: "tag of the last entry (resealed)".into(),
            at: tag_at(n - 1),
            mask: 0x01,
            resealed: true,
        },
        Flip {
            region: "tag of entry 3 (resealed)".into(),
            at: tag_at(3.min(n - 1)),
            mask: 0x80,
            resealed: true,
        },
    ];
    let keys = base.keys_of(o);
    for flip in &flips {
        let fx = flipped(&base, p, flip);
        let mut cache = G5Cache::new();
        for g in [0u8, 1] {
            for (i, k) in keys.iter().enumerate().step_by(5) {
                for pass in 0..2 {
                    let ctx = format!("{}: gap {g}, key {i} {}, pass {pass}", fx.name, show(k));
                    let got = run_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
                    assert!(
                        matches!(got.result, Err(Error::Corruption(_))),
                        "{ctx}: want Corruption, got {:?}",
                        got.result.as_ref().map(|f| f.map(|f| f.seq))
                    );
                    assert!(
                        got.inserts.is_empty(),
                        "{ctx}: the bad page's read admitted {:?}",
                        got.inserts
                    );
                    assert!(
                        cache.resident().is_empty(),
                        "{ctx}: the cache holds {:?}",
                        cache.resident()
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// SpareSkipsUniqueness

/// Cold `get`s on one thread through a cache that keeps nothing (so every
/// page read becomes the thread's spare at the end of its operation) and
/// through a cache the test empties now and then, over an inline-only
/// table and one with short runs, at gaps 0 and 1: every answer equals the
/// model, and every resident page holds the file's bytes. A frame reused
/// with another page's bytes fails here.
pub fn cold_gets_through_recycled_frames_match_the_model() {
    for fx in [inline_only(), small_runs(2)] {
        on_fresh_thread(|| {
            let mut off = DropCache::default();
            let mut kept = G5Cache::new();
            let mut keys: Vec<Vec<u8>> = fx.entries.iter().map(|e| e.key.clone()).collect();
            keys.dedup();
            for g in [0u8, 1] {
                for (i, k) in keys.iter().enumerate().step_by(3) {
                    let ctx = format!("{}: gap {g}, key {i} {}", fx.name, show(k));
                    // The cache off.
                    let mut out = Vec::new();
                    let r = fx.table.get_value_gap(k, MAX_SEQ, &mut off, &mut out, g);
                    check_answer(&fx, k, r, &out, &format!("{ctx} (cache off)"));
                    // A cache that keeps pages, emptied every 16 keys.
                    if i % 48 == 0 {
                        kept.clear();
                    }
                    let got = run_get(&fx, &mut kept, k, MAX_SEQ, g, &ctx);
                    assert!(
                        ok_or_corruption(&fx, &got, k, MAX_SEQ, &ctx),
                        "{ctx}: an intact table gave Corruption"
                    );
                    assert_resident_is_the_file(&mut kept, &fx, false, &ctx);
                    // And again from the cache.
                    let got = run_get(&fx, &mut kept, k, MAX_SEQ, g, &ctx);
                    assert!(
                        ok_or_corruption(&fx, &got, k, MAX_SEQ, &format!("{ctx} (hit)")),
                        "{ctx}: an intact table gave Corruption on a hit"
                    );
                }
            }
            assert!(off.inserts > 0, "{}: test bug: nothing admitted", fx.name);
        });
    }
}

/// The answer of `get_value_gap` (`r`, `out`) at `MAX_SEQ` equals the
/// model.
pub fn check_answer(
    fx: &Fixture,
    key: &[u8],
    r: gluon_storage::Result<Option<gluon_storage::table2::Found>>,
    out: &[u8],
    ctx: &str,
) {
    check_answer_at(fx, key, MAX_SEQ, r, out, ctx);
}

/// The answer of `get_value_gap` (`r`, `out`) at `snap` equals the
/// model.
pub fn check_answer_at(
    fx: &Fixture,
    key: &[u8],
    snap: gluon_storage::key::Seq,
    r: gluon_storage::Result<Option<gluon_storage::table2::Found>>,
    out: &[u8],
    ctx: &str,
) {
    let found = r.unwrap_or_else(|e| panic!("{ctx}: get_value_gap: {e}"));
    let want = want_of(&fx.entries, key, snap);
    match (&found, &want) {
        (None, None) => {}
        (Some(f), Some((seq, _, v))) => {
            assert_eq!(f.seq, *seq, "{ctx}: the version found");
            assert!(
                out == v.as_slice(),
                "{ctx}: a wrong value: {} B, want {} B",
                out.len(),
                v.len()
            );
        }
        _ => panic!(
            "{ctx}: found {:?}, want {:?}",
            found.map(|f| f.seq),
            want.map(|w| w.0)
        ),
    }
}

/// `Db::get` on a 16-page cache in steady eviction (so the engine hands
/// evicted frames back as spares), on one thread, over inline groups and
/// groups with runs, three shuffled passes: every answer equals the model,
/// and the charge is the resident pages'.
pub fn engine_gets_through_evicted_frames_match_the_model() {
    let s = Store::build(
        "getcpu engine recycle",
        &[
            Region::new("a", 1_500, all_inline),
            Region::new("b", 1_200, quarter_runs),
        ],
    );
    let cache = 16 * PAGE_COST;
    let o = g4_util::read_opts(cache);
    let (db, _log) = s.open(o, "getcpu engine recycle");
    let mut rng = Rng::new(0x045);
    let n = s.keys.len() as u64;
    for pass in 0..3 {
        for op in 0..s.keys.len() {
            let k = &s.keys[rng.below(n) as usize];
            let ctx = format!("pass {pass}, op {op}, get {}", show(k));
            let got = db.get(k).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert!(
                got.as_ref() == s.model.get(k),
                "{ctx}: got {:?} B, want {:?} B",
                got.as_ref().map(Vec::len),
                s.model.get(k).map(Vec::len)
            );
        }
        g4_util::assert_charge(&db, cache, &format!("after pass {pass}"));
    }
    g3c_util::check_gets(&db, &s.model, &s.keys, "the last pass, in key order");
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// TagPassSkipsLastLane

/// The entry counts the tag pass is tested at.
pub const TAG_NS: [usize; 5] = [1, 15, 16, 17, 256];

/// Keys for one tag-pass case: `n` keys around length `len` in one of
/// four shapes (0: distinct random bytes; 1: one shared prefix of `len /
/// 2` bytes; 2: ties, every key equal; 3: lengths mixed across the lanes,
/// `FF` bytes, shared prefixes of `len - 1`).
pub fn tag_keys(rng: &mut SimRng, n: usize, len: usize, shape: u8) -> Vec<Vec<u8>> {
    let mut rand = |l: usize| -> Vec<u8> { (0..l).map(|_| rng.next_u64() as u8).collect() };
    match shape {
        0 => (0..n).map(|_| rand(len)).collect(),
        1 => {
            let pre = rand(len / 2);
            (0..n)
                .map(|_| {
                    let mut k = pre.clone();
                    k.extend(rand(len - len / 2));
                    k
                })
                .collect()
        }
        2 => {
            let k = rand(len);
            vec![k; n]
        }
        _ => {
            let base = rand(len);
            (0..n)
                .map(|i| {
                    let l = match i % 4 {
                        0 => len,
                        1 => (len * 7 + 3) % 1_025,
                        2 => len.saturating_sub(1),
                        _ => (len + 513) % 1_025,
                    };
                    let mut k = vec![0xFF; l];
                    let c = l.min(base.len()).saturating_sub(1);
                    k[..c].copy_from_slice(&base[..c]);
                    if i % 8 == 5 && l > 0 {
                        k[l - 1] = i as u8;
                    }
                    k
                })
                .collect()
        }
    }
}

/// [`tag_pass`] against `tag(key_hash(k))` per key, at every key length
/// `0..=1,024` (`step` 1) and every `n` of [`TAG_NS`], in every shape of
/// [`tag_keys`]. `out` starts as the complement of the right tags, so a
/// lane the pass skips is caught.
pub fn tag_pass_matches_tag_of_key_hash_step(step: usize) {
    let mut rng = SimRng::new(0x0045_7A65);
    for len in (0..=1_024usize).step_by(step) {
        for n in TAG_NS {
            for shape in 0..4u8 {
                let keys = tag_keys(&mut rng, n, len, shape);
                let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
                let want: Vec<u8> = refs.iter().map(|k| tag(key_hash(k))).collect();
                let mut out: Vec<u8> = want.iter().map(|t| !t).collect();
                tag_pass(&refs, &mut out);
                for i in 0..n {
                    assert_eq!(
                        out[i],
                        want[i],
                        "key length {len}, n {n}, shape {shape}: lane {i} (of 4: {}) of key {} \
                         ({} B): the batched tag is not tag(key_hash(key))",
                        i % 4,
                        show(&keys[i]),
                        keys[i].len()
                    );
                }
            }
        }
    }
}

/// [`tag_pass_matches_tag_of_key_hash_step`] at every length.
pub fn tag_pass_matches_tag_of_key_hash() {
    tag_pass_matches_tag_of_key_hash_step(1);
}

/// A table whose key pages hold keys of lengths 0 to 1,024, shared
/// prefixes and head ties (keys equal in their first bytes), with
/// several versions of some keys.
pub fn tag_fixture() -> Fixture {
    let mut es = Vec::new();
    let mut seq = 10;
    let mut push = |k: Vec<u8>, versions: usize, es: &mut Vec<Entry>| {
        for v in 0..versions {
            seq += 1;
            let value = val(&k, v as u64, 20 + (seq as usize % 60));
            es.push(Entry::put(&k, seq, value));
        }
    };
    push(Vec::new(), 1, &mut es);
    for i in 0..300usize {
        // Short keys sharing a 4-byte head: ties the order check breaks on
        // the suffix.
        let mut k = b"tie-".to_vec();
        k.extend(format!("{i:05}").bytes());
        push(k, 1 + usize::from(i % 37 == 0) * 3, &mut es);
    }
    for i in 0..300usize {
        push(key16(i), 1, &mut es);
    }
    for len in [
        1usize, 2, 3, 4, 5, 15, 16, 17, 31, 64, 100, 255, 256, 511, 512, 1_000, 1_023, 1_024,
    ] {
        for j in 0..6u8 {
            let mut k = vec![0xFF; len];
            k[len - 1] = 0xF0 + j;
            push(k, 1, &mut es);
            let mut k = vec![b'p'; len];
            k[len - 1] = b'a' + j;
            push(k, 1, &mut es);
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    es.retain(|e| seen.insert((e.key.clone(), e.seq)));
    Fixture::build("tag fixture", config(512, 0, 128, 2), es)
}

/// Every entry's tag byte of every key page of [`tag_fixture`], flipped
/// and resealed: the verifier (the whole page, as a load runs it) rejects
/// the page with `Corruption`, at every SIMD level this CPU has; the
/// intact pages pass.
pub fn a_flipped_tag_of_any_entry_is_corruption() {
    let fx = tag_fixture();
    let ctx = fx.oracle.context();
    let levels = SimdLevel::available();
    let mut flips = 0;
    let mut lanes = [0usize; 4];
    for o in 0..fx.geo.groups() {
        let p = fx.geo.page[o as usize];
        let at = p as usize * PAGE_SIZE;
        let page: [u8; PAGE_SIZE] = fx.bytes[at..at + PAGE_SIZE].try_into().unwrap();
        let n = key_hdr(&page).n;
        for &level in &levels {
            let k: &'static Kernels = Kernels::for_level(level).unwrap();
            test_check(&page, p, &ctx, None, k, false).unwrap_or_else(|e| {
                panic!(
                    "{}: key page {p} ({level:?}): an intact page rejected: {e}",
                    fx.name
                )
            });
        }
        for i in 0..n {
            for mask in [0x01u8, 0x80] {
                let mut bad = page;
                bad[tag_at(i)] ^= mask;
                reseal(&mut bad, fx.id.seed());
                for &level in &levels {
                    let k: &'static Kernels = Kernels::for_level(level).unwrap();
                    match test_check(&bad, p, &ctx, None, k, false) {
                        Err(Error::Corruption(_)) => {}
                        other => panic!(
                            "{}: key page {p} ({level:?}, n {n}): entry {i}'s tag ^ {mask:#04x} \
                             (lane {} of 4): want Corruption, got {:?}",
                            fx.name,
                            i % 4,
                            other.map(|_| ())
                        ),
                    }
                }
                flips += 1;
            }
            lanes[i % 4] += 1;
        }
    }
    assert!(
        flips >= 200 && lanes.iter().all(|&l| l >= 20),
        "test bug: {flips} flips, lanes {lanes:?}"
    );
}
