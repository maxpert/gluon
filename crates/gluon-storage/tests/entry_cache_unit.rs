//! Slice 025 (design 04 §4), the entry cache on its own: the formulas of
//! §4.2, the SIMD bucket probe against its scalar oracle at every level
//! (§4.8 "Bucket probe"), the validity rule of §4.3 at random read seqs,
//! negative entries (§4.5), the stamp and the kill (§4.4), the entry size
//! limit, and the fixed split of the share (§4.6).
//!
//! The unit API takes the key's hash as an argument (the `Db` passes
//! `key_hash(key)`), so these tests can put keys in one bucket, or give
//! two keys one hash, on purpose.
//!
//! Seeds: `GLUON_EC_UNIT_SEEDS` (default 8), `GLUON_EC_UNIT_SEED=n`
//! replays one. A failure names its seed.
//!
//! Slice 051 (§4.5 amendment, B2): an absent key's first miss records only
//! its ghost fingerprint and its second fills it, so the tests here that
//! need an absent entry fill it twice ([`fill_absent`]);
//! `entry_cache_policy.rs` tests the first miss itself.

mod entry_cache_util;

use std::panic::{AssertUnwindSafe, catch_unwind};

use entry_cache_util::{panic_text, seeds};
use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::Error;
use gluon_storage::entry_cache::{
    BUCKET_BYTES, EntryCache, Fill, GHOST_LINE_BYTES, MIN_SHARE_BYTES, Ring, STAMP_SLOTS,
    STAMP_TABLE_BYTES, State, WAYS, bucket_of, check_of, entry_bytes, probe_mask,
    probe_mask_scalar, stamp_slot, tag_of,
};
use gluon_storage::fs::SimRng;
use gluon_storage::key::{Seq, key_hash};

const MIB: u64 = 1 << 20;

fn for_each_seed(test: &str, f: impl Fn(u64)) {
    for seed in seeds("GLUON_EC_UNIT_SEEDS", "GLUON_EC_UNIT_SEED", 8) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            panic!(
                "{test}: seed {seed} failed (replay with GLUON_EC_UNIT_SEED={seed}): {}",
                panic_text(&*p)
            );
        }
    }
}

/// A 4 MiB cache in one stripe: the smallest share, and a layout the
/// tests can compute.
fn small() -> EntryCache {
    EntryCache::with_stripes(4 * MIB, 1024, 1).expect("4 MiB cache")
}

/// An absent entry for `key`, as a `get` that misses twice makes it (slice
/// 051, B2): the first fill records the ghost (what it returns is not
/// specified), the second fills. Returns the second fill.
fn fill_absent(c: &EntryCache, h: u64, key: &[u8], as_of: Seq, vseq: Seq) -> Fill {
    let _ = c.fill(h, key, None, as_of, vseq);
    c.fill(h, key, None, as_of, vseq)
}

/// Hashes worth testing at their edges.
fn edge_hashes() -> Vec<u64> {
    let mut v = vec![0, 1, u64::MAX, u64::MAX - 1, 1 << 63, (1 << 63) - 1];
    for top in [0x00u64, 0x01, 0x7F, 0x80, 0xFE, 0xFF] {
        v.push(top << 56);
        v.push((top << 56) | 0x00FF_FFFF_FFFF_FFFF);
    }
    v
}

// ---------------------------------------------------------------------------
// §4.2 formulas

#[test]
fn tag_is_one_plus_the_top_byte_mod_255_and_never_zero() {
    let mut rng = SimRng::new(0x7A6);
    let mut hs = edge_hashes();
    hs.extend((0..10_000).map(|_| rng.next_u64()));
    for h in hs {
        let want = (1 + (h >> 56) % 255) as u8;
        assert_eq!(tag_of(h), want, "tag_of({h:#018x})");
        assert_ne!(tag_of(h), 0, "tag 0 marks an empty way: {h:#018x}");
    }
    // The two top bytes that fold together: 0x00 and 0xFF both give 1.
    assert_eq!(tag_of(0), 1);
    assert_eq!(tag_of(0xFF << 56), 1);
    assert_eq!(tag_of(0xFE << 56), 255);
}

#[test]
fn check_is_bits_32_to_47() {
    let mut rng = SimRng::new(0xC8EC);
    let mut hs = edge_hashes();
    hs.extend((0..10_000).map(|_| rng.next_u64()));
    for h in hs {
        assert_eq!(check_of(h), (h >> 32) as u16, "check_of({h:#018x})");
    }
    assert_eq!(check_of(0x0000_ABCD_0000_0000), 0xABCD);
    assert_eq!(check_of(0xFFFF_0000_FFFF_FFFF), 0);
}

#[test]
fn bucket_is_the_multiply_high() {
    let mut rng = SimRng::new(0xB0C);
    let counts = [1u64, 2, 3, 7, 4096, 16_384, 262_143, 1 << 40, u64::MAX];
    let mut hs = edge_hashes();
    hs.extend((0..2_000).map(|_| rng.next_u64()));
    for &n in &counts {
        for &h in &hs {
            let want = ((u128::from(h) * u128::from(n)) >> 64) as u64;
            let got = bucket_of(h, n);
            assert_eq!(got, want, "bucket_of({h:#018x}, {n})");
            assert!(got < n, "bucket_of({h:#018x}, {n}) = {got} out of range");
        }
    }
}

#[test]
fn stamp_slot_is_bits_16_to_31() {
    let mut rng = SimRng::new(0x57A);
    let mut hs = edge_hashes();
    hs.extend((0..10_000).map(|_| rng.next_u64()));
    for h in hs {
        let got = stamp_slot(h);
        assert_eq!(got, ((h >> 16) % STAMP_SLOTS as u64) as usize, "{h:#018x}");
        assert!(got < STAMP_SLOTS);
    }
}

#[test]
fn entry_bytes_is_align8_of_32_plus_key_plus_value() {
    for (k, v, want) in [
        (0, 0, 32),
        (1, 0, 40),
        (8, 0, 40),
        (8, 24, 64),
        (9, 24, 72),
        (8, 984, 1024),
        (8, 985, 1032),
        (992, 0, 1024),
        (993, 0, 1032),
        (65_535, 0, 65_568),
    ] {
        assert_eq!(entry_bytes(k, v), want, "entry_bytes({k}, {v})");
    }
    for k in 0..40usize {
        for v in 0..40usize {
            let want = (32 + k + v).div_ceil(8) as u64 * 8;
            assert_eq!(entry_bytes(k, v), want, "entry_bytes({k}, {v})");
        }
    }
}

// ---------------------------------------------------------------------------
// §4.8 "Bucket probe": the SIMD path against the scalar loop

/// The test's own oracle: ways whose tag and check both match.
fn oracle(tags: &[u8; WAYS], checks: &[u16; WAYS], h: u64) -> u16 {
    let (t, c) = ((1 + (h >> 56) % 255) as u8, (h >> 32) as u16);
    let mut m = 0u16;
    for i in 0..WAYS {
        if tags[i] == t && checks[i] == c {
            m |= 1 << i;
        }
    }
    m
}

/// Bucket shapes: full of random tags, empty, every way colliding on the
/// tag (with the check equal, half equal, or random), and mixed with
/// empty ways.
fn buckets(rng: &mut SimRng, h: u64) -> Vec<([u8; WAYS], [u16; WAYS])> {
    let (t, c) = ((1 + (h >> 56) % 255) as u8, (h >> 32) as u16);
    let mut out = Vec::new();
    let rand_tags = |rng: &mut SimRng| {
        let mut a = [0u8; WAYS];
        for x in &mut a {
            *x = 1 + rng.below(255) as u8;
        }
        a
    };
    let rand_checks = |rng: &mut SimRng| {
        let mut a = [0u16; WAYS];
        for x in &mut a {
            *x = rng.next_u64() as u16;
        }
        a
    };
    // Full, random.
    out.push((rand_tags(rng), rand_checks(rng)));
    // Empty.
    out.push(([0u8; WAYS], [0u16; WAYS]));
    out.push(([0u8; WAYS], [c; WAYS]));
    // Colliding tags.
    out.push(([t; WAYS], [c; WAYS]));
    let mut half = [c; WAYS];
    for (i, x) in half.iter_mut().enumerate() {
        if i % 2 == 1 {
            *x = c.wrapping_add(1);
        }
    }
    out.push(([t; WAYS], half));
    out.push(([t; WAYS], rand_checks(rng)));
    // Colliding checks, other tags.
    out.push(([t.wrapping_add(1).max(1); WAYS], [c; WAYS]));
    // Mixed: random ways set to the needle, others empty or random.
    let mut tags = rand_tags(rng);
    let mut checks = rand_checks(rng);
    for i in 0..WAYS {
        match rng.below(4) {
            0 => tags[i] = 0,
            1 => {
                tags[i] = t;
                checks[i] = c;
            }
            2 => tags[i] = t,
            _ => {}
        }
    }
    out.push((tags, checks));
    out
}

#[test]
fn probe_matches_the_scalar_oracle_at_every_level() {
    let levels: Vec<SimdLevel> = SimdLevel::ALL
        .into_iter()
        .filter(|l| l.is_available())
        .collect();
    assert!(levels.contains(&SimdLevel::Scalar));
    for_each_seed("probe_matches_the_scalar_oracle_at_every_level", |seed| {
        let mut rng = SimRng::new(seed ^ 0x9B0B);
        let mut hs = edge_hashes();
        hs.extend((0..300).map(|_| rng.next_u64()));
        let mut cases = 0u64;
        for h in hs {
            for (tags, checks) in buckets(&mut rng, h) {
                let want = oracle(&tags, &checks, h);
                assert_eq!(
                    probe_mask_scalar(&tags, &checks, h),
                    want,
                    "scalar probe, h {h:#018x}, tags {tags:?}, checks {checks:?}"
                );
                for &l in &levels {
                    let k = Kernels::for_level(l).unwrap();
                    assert_eq!(
                        probe_mask(k, &tags, &checks, h),
                        want,
                        "{} probe, h {h:#018x}, tags {tags:?}, checks {checks:?}",
                        l.name()
                    );
                }
                cases += 1;
            }
        }
        assert!(cases > 2_000);
    });
}

#[test]
fn an_empty_bucket_matches_no_hash() {
    let mut rng = SimRng::new(0xE);
    for l in SimdLevel::ALL.into_iter().filter(|l| l.is_available()) {
        let k = Kernels::for_level(l).unwrap();
        for h in edge_hashes()
            .into_iter()
            .chain((0..1000).map(|_| rng.next_u64()))
        {
            // Every check equal to the needle's: only the tag can say no.
            let checks = [check_of(h); WAYS];
            assert_eq!(probe_mask(k, &[0; WAYS], &checks, h), 0, "{}", l.name());
        }
    }
}

// The kernel the probe is built on, `match16_u8`, against a loop over
// bucket-shaped tags is checked in `entry_cache_baseline.rs`, which builds
// on `main`.

// ---------------------------------------------------------------------------
// §4.3 validity

/// The rule: a reader at `s` may use a `LIVE` entry when `s >= as_of`, or
/// `vseq <= s < as_of`.
fn usable(s: Seq, as_of: Seq, vseq: Seq) -> bool {
    s >= as_of || (vseq <= s && s < as_of)
}

#[test]
fn validity_rule_at_random_read_seqs() {
    for_each_seed("validity_rule_at_random_read_seqs", |seed| {
        let mut rng = SimRng::new(seed ^ 0x4_3);
        let c = small();
        let mut entries = Vec::new();
        for i in 0..400u32 {
            let key = format!("v{seed}-{i}").into_bytes();
            let h = key_hash(&key);
            let as_of = 1 + rng.below(1 << 20);
            let vseq = match rng.below(4) {
                0 => 0,
                1 => as_of,
                _ => rng.below(as_of + 1),
            };
            let answer: Option<Vec<u8>> = if rng.chance(1, 3) {
                None
            } else {
                let n = rng.below(200);
                Some(entry_cache_util::rand_bytes(&mut rng, n))
            };
            let f = match &answer {
                Some(v) => c.fill(h, &key, Some(v), as_of, vseq),
                None => fill_absent(&c, h, &key, as_of, vseq),
            };
            assert_eq!(
                f,
                Fill::Live,
                "fill {i}: no stamp is set, so it must go live"
            );
            entries.push((key, h, as_of, vseq, answer));
        }
        for (key, h, as_of, vseq, answer) in &entries {
            let mut ss = vec![
                0,
                1,
                vseq.saturating_sub(1),
                *vseq,
                vseq + 1,
                as_of - 1,
                *as_of,
                as_of + 1,
                u64::MAX >> 8,
            ];
            for _ in 0..12 {
                ss.push(rng.below(as_of * 2 + 2));
            }
            for s in ss {
                let got = c.get(*h, key, s);
                if usable(s, *as_of, *vseq) {
                    assert_eq!(
                        got.as_ref(),
                        Some(answer),
                        "s {s}, as_of {as_of}, vseq {vseq}: the entry is usable"
                    );
                } else {
                    assert_eq!(
                        got, None,
                        "s {s}, as_of {as_of}, vseq {vseq}: below vseq, the reader falls through"
                    );
                }
            }
        }
    });
}

#[test]
fn an_absent_entry_without_a_version_serves_every_read_seq() {
    let c = small();
    let key = b"never-written";
    let h = key_hash(key);
    assert_eq!(fill_absent(&c, h, key, 500, 0), Fill::Live);
    for s in [0, 1, 7, 499, 500, 501, u64::MAX >> 8] {
        assert_eq!(c.get(h, key, s), Some(None), "absent, vseq 0, at {s}");
    }
}

#[test]
fn an_absent_entry_from_a_tombstone_serves_from_the_tombstone_on() {
    let c = small();
    let key = b"deleted";
    let h = key_hash(key);
    // The tombstone is at 40; the get resolved at 90.
    assert_eq!(fill_absent(&c, h, key, 90, 40), Fill::Live);
    for s in [0, 1, 39] {
        assert_eq!(c.get(h, key, s), None, "below the tombstone, at {s}");
    }
    for s in [40, 41, 89, 90, 91, 1 << 40] {
        assert_eq!(
            c.get(h, key, s),
            Some(None),
            "at or above the tombstone, at {s}"
        );
    }
}

#[test]
fn an_empty_value_is_a_value_not_an_absence() {
    let c = small();
    let key = b"empty";
    let h = key_hash(key);
    assert_eq!(c.fill(h, key, Some(b""), 10, 10), Fill::Live);
    assert_eq!(c.get(h, key, 10), Some(Some(Vec::new())));
    let v = c.peek(h, key).expect("linked");
    assert_eq!(v.value, Some(Vec::new()));
}

#[test]
fn a_fill_records_what_it_was_given() {
    let c = small();
    let key = b"k";
    let h = key_hash(key);
    assert_eq!(c.fill(h, key, Some(b"value"), 77, 70), Fill::Live);
    let v = c.peek(h, key).expect("linked");
    assert_eq!(v.state, State::Live);
    assert_eq!(v.value.as_deref(), Some(&b"value"[..]));
    assert_eq!((v.as_of, v.vseq), (77, 70));
    assert_eq!(v.ring, Ring::S, "a new entry goes to probation (§4.5)");
    assert_eq!(v.freq, 0);
    let st = c.stats();
    assert_eq!((st.entries, st.fills), (1, 1));
    // A peek counts no hit.
    assert_eq!(c.peek(h, key).unwrap().freq, 0);
}

// ---------------------------------------------------------------------------
// §4.4 stamp and kill, unit level

#[test]
fn a_stamp_above_as_of_kills_the_fill() {
    let c = small();
    let key = b"stamped";
    let h = key_hash(key);
    c.stamp(h, 10);
    assert_eq!(c.fill(h, key, Some(b"old"), 9, 3), Fill::Killed);
    assert_eq!(c.peek(h, key), None, "a killed fill is never linked");
    assert_eq!(c.get(h, key, 100), None);
    assert_eq!(c.stats().killed_fills, 1);
    // At the stamp's seq the fill saw the write: it goes live.
    assert_eq!(c.fill(h, key, Some(b"new"), 10, 10), Fill::Live);
    assert_eq!(c.get(h, key, 10), Some(Some(b"new".to_vec())));
    assert_eq!(c.stats().stamp_stores, 1);
}

#[test]
fn stamps_are_per_slot() {
    let c = small();
    let h = 0x1234_5678_9ABC_DEF0u64;
    // Same bits 16-31, so the same slot; everything else differs.
    let same = h ^ 0xFFFF_FFFF_0000_FFFF;
    // Different bits 16-31.
    let other = h ^ 0x0000_0000_0001_0000;
    assert_eq!(stamp_slot(same), stamp_slot(h));
    assert_ne!(stamp_slot(other), stamp_slot(h));
    c.stamp(h, 20);
    // A stamp collision kills an entry that was fine (§4.4, "Details").
    assert_eq!(c.fill(same, b"same-slot", Some(b"x"), 15, 1), Fill::Killed);
    assert_eq!(c.fill(other, b"other-slot", Some(b"x"), 15, 1), Fill::Live);
}

#[test]
fn a_kill_unlinks_the_entry() {
    let c = small();
    let (k1, k2) = (b"one".as_slice(), b"two".as_slice());
    let (h1, h2) = (key_hash(k1), key_hash(k2));
    assert_eq!(c.fill(h1, k1, Some(b"1"), 5, 5), Fill::Live);
    assert_eq!(fill_absent(&c, h2, k2, 5, 0), Fill::Live);
    c.kill(h1, k1);
    assert_eq!(c.peek(h1, k1), None);
    assert_eq!(c.get(h1, k1, 5), None);
    assert_eq!(c.get(h2, k2, 5), Some(None), "the other entry stays");
    let st = c.stats();
    assert_eq!((st.kills, st.entries), (1, 1));
    // Killing a key with no entry kills nothing.
    c.kill(key_hash(b"three"), b"three");
    assert_eq!(c.stats().kills, 1);
    c.kill(h2, k2);
    assert_eq!(c.stats().kills, 2);
    assert_eq!(c.stats().entries, 0);
}

#[test]
fn a_late_fill_never_hides_a_newer_answer() {
    // A reader at 5 resolved "old"; the key was written at 6 (stamp, kill);
    // a reader at 6 filled "new"; then the reader at 5 fills late.
    let c = small();
    let key = b"k";
    let h = key_hash(key);
    c.stamp(h, 6);
    c.kill(h, key);
    assert_eq!(c.fill(h, key, Some(b"new"), 6, 6), Fill::Live);
    assert_eq!(c.fill(h, key, Some(b"old"), 5, 2), Fill::Killed);
    for s in [6, 7, 100] {
        let got = c.get(h, key, s);
        assert!(
            got.is_none() || got == Some(Some(b"new".to_vec())),
            "at {s}: got {got:?}; only \"new\" or a miss is right"
        );
    }
}

// ---------------------------------------------------------------------------
// Keys told apart; edge keys

#[test]
fn keys_with_one_hash_are_told_apart_by_their_bytes() {
    let c = small();
    let h = 0xDEAD_BEEF_0BAD_F00D;
    let keys: [&[u8]; 6] = [b"", b"a", b"ab", b"abc", b"\xFF", b"\xFF\xFF"];
    for (i, k) in keys.iter().enumerate() {
        let v = format!("v{i}").into_bytes();
        assert_eq!(c.fill(h, k, Some(&v), 9, 9), Fill::Live, "key {i}");
    }
    for (i, k) in keys.iter().enumerate() {
        assert_eq!(
            c.get(h, k, 9),
            Some(Some(format!("v{i}").into_bytes())),
            "key {i}"
        );
    }
    // A key never filled under the same hash, a prefix of one that was.
    assert_eq!(c.get(h, b"abcd", 9), None);
    assert_eq!(c.get(h, b"\xFF\xFF\xFF", 9), None);
    c.kill(h, b"ab");
    assert_eq!(c.get(h, b"ab", 9), None);
    assert_eq!(c.get(h, b"abc", 9), Some(Some(b"v3".to_vec())));
    assert_eq!(c.get(h, b"a", 9), Some(Some(b"v1".to_vec())));
}

#[test]
fn a_key_under_another_hash_misses() {
    let c = small();
    let key = b"k";
    let h = key_hash(key);
    assert_eq!(c.fill(h, key, Some(b"v"), 3, 3), Fill::Live);
    assert_eq!(
        c.get(h ^ 1, key, 3),
        None,
        "same key, other hash (other low bits)"
    );
    assert_eq!(c.get(h ^ (1 << 40), key, 3), None, "same key, other check");
}

#[test]
fn ff_and_empty_keys_and_values() {
    let c = small();
    let ff: Vec<Vec<u8>> = vec![
        vec![],
        vec![0xFF],
        vec![0xFF; 8],
        vec![0xFF; 200],
        vec![0x00; 3],
    ];
    for (i, k) in ff.iter().enumerate() {
        let h = key_hash(k);
        let v = vec![0xFF; i * 7];
        assert_eq!(c.fill(h, k, Some(&v), 4, 4), Fill::Live, "key {i}");
        assert_eq!(c.get(h, k, 4), Some(Some(v)), "key {i}");
    }
}

// ---------------------------------------------------------------------------
// The size limit (§4.2)

#[test]
fn entries_over_max_entry_bytes_are_not_cached() {
    let c = small();
    let k8 = b"12345678";
    let h = key_hash(k8);
    assert_eq!(
        c.fill(h, k8, Some(&[7; 984]), 5, 5),
        Fill::Live,
        "1,024 bytes fits"
    );
    assert_eq!(c.get(h, k8, 5), Some(Some(vec![7; 984])));
    let k9 = b"123456789";
    let h9 = key_hash(k9);
    assert_eq!(
        c.fill(h9, k9, Some(&[7; 984]), 5, 5),
        Fill::TooLarge,
        "1,032 bytes"
    );
    assert_eq!(c.peek(h9, k9), None);
    // Absent entries count their key.
    let kk = vec![b'k'; 992];
    assert_eq!(fill_absent(&c, key_hash(&kk), &kk, 5, 0), Fill::Live);
    let kk = vec![b'k'; 993];
    assert_eq!(c.fill(key_hash(&kk), &kk, None, 5, 0), Fill::TooLarge);
    // A key longer than a u16 can say is never cached, whatever the limit.
    let big = EntryCache::with_stripes(4 * MIB, 1 << 20, 1).unwrap();
    let kk = vec![b'k'; 65_536];
    let f = big.fill(key_hash(&kk), &kk, None, 5, 0);
    assert_eq!(f, Fill::TooLarge, "klen 65,536 does not fit the u16 klen");
    // A smaller limit.
    let tiny = EntryCache::with_stripes(4 * MIB, 64, 1).unwrap();
    assert_eq!(tiny.fill(h, k8, Some(&[1; 24]), 5, 5), Fill::Live);
    assert_eq!(tiny.fill(h9, k9, Some(&[1; 24]), 5, 5), Fill::TooLarge);
}

// ---------------------------------------------------------------------------
// §4.6 the share and its fixed split

#[test]
fn a_share_under_4_mib_is_invalid() {
    for share in [0, 1, MIN_SHARE_BYTES - 1] {
        match EntryCache::with_stripes(share, 1024, 1) {
            Err(Error::InvalidArgument(_)) => {}
            other => panic!("share {share}: {other:?}, want InvalidArgument"),
        }
        match EntryCache::new(share, 1024) {
            Err(Error::InvalidArgument(_)) => {}
            other => panic!("share {share}: {other:?}, want InvalidArgument"),
        }
    }
    assert!(EntryCache::with_stripes(MIN_SHARE_BYTES, 1024, 1).is_ok());
}

#[test]
fn the_share_is_split_as_the_table_says() {
    for share in [4 * MIB, 4 * MIB + 12_345, 16 * MIB, 40 * MIB + 7] {
        for stripes in [1u32, 4] {
            let c = EntryCache::with_stripes(share, 1024, stripes).unwrap();
            let l = c.layout();
            let ctx = format!("share {share}, stripes {stripes}: {l:?}");
            assert_eq!(l.stripes, stripes, "{ctx}");
            assert_eq!(l.stamp_bytes, STAMP_TABLE_BYTES, "{ctx}: 512 KiB of stamps");
            assert_eq!(STAMP_TABLE_BYTES, 512 << 10);
            assert_eq!(l.bucket_bytes, l.buckets * BUCKET_BYTES, "{ctx}");
            let eighth = share / 8;
            assert!(
                l.bucket_bytes <= eighth
                    && l.bucket_bytes + BUCKET_BYTES * u64::from(stripes) > eighth,
                "{ctx}: buckets are 1/8 of the share"
            );
            let rings = l.ring_s_bytes + l.ring_m_bytes;
            assert_eq!(
                l.ghost_bytes % GHOST_LINE_BYTES,
                0,
                "{ctx}: whole 64-byte lines"
            );
            let ghost_want = rings / 128;
            let tol = 2 * GHOST_LINE_BYTES * u64::from(stripes);
            assert!(
                l.ghost_bytes.abs_diff(ghost_want) <= tol,
                "{ctx}: ghost set is 1/128 of the ring bytes ({ghost_want})"
            );
            assert_eq!(l.ring_s_bytes % 8, 0, "{ctx}: rings in units of 8 bytes");
            assert_eq!(l.ring_m_bytes % 8, 0, "{ctx}");
            assert!(
                (l.ring_s_bytes * 10).abs_diff(rings) <= 80 * u64::from(stripes),
                "{ctx}: S is 10% of the rings"
            );
            assert!(l.total() <= share, "{ctx}: inside the share");
            assert!(
                share - l.total() <= 1024 * u64::from(stripes),
                "{ctx}: the rings take the rest ({} bytes left over)",
                share - l.total()
            );
            let alloc = c.allocated_bytes();
            assert!(
                l.total() <= alloc && alloc <= share,
                "{ctx}: allocated {alloc}"
            );
            assert_eq!(c.stats().allocated_bytes, alloc, "{ctx}");
            assert_eq!(c.stats().share_bytes, share, "{ctx}");
        }
    }
}

#[test]
fn worked_example_80_mib_at_20_percent() {
    // §4.6: 16 MiB; buckets 2 MiB (262K slots); rings about 13.4 MiB.
    let c = EntryCache::with_stripes(16 * MIB, 1024, 1).unwrap();
    let l = c.layout();
    assert_eq!(l.bucket_bytes, 2 * MIB);
    assert_eq!(l.buckets * WAYS as u64, 262_144);
    let rings = (l.ring_s_bytes + l.ring_m_bytes) as f64 / MIB as f64;
    assert!((13.35..13.45).contains(&rings), "rings {rings} MiB");
}
