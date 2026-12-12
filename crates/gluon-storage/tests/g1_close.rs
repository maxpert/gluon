//! Slice 034 (G1), acceptance 3: the five close rules of design 04 §1.4.
//!
//! The partition into key pages must equal a greedy oracle written from
//! §1.4 (`g1_util::oracle_partition`, all five rules and the three fill
//! shares with `run_limit = R × 4,096` while rule 5 can apply), every
//! region must read back, and each page's bytes must equal the oracle's.
//!
//! - `tie_min_fill` in {0, 50, 75, 100} on shape 3 at 4, 16, 32, 64 and 150
//!   keys per entity.
//! - One case per fill share in which that share alone decides a close,
//!   each caught by mutation (the oracle with that share dropped differs,
//!   and the canaries `DropFill*` must fail it).
//! - Rule 5 with `S` in {0, 128, 4,096} and `R` in {1, 2, 5, 64}: a run
//!   that ends exactly at `R` pages; values of `S` and `S + 1` bytes at the
//!   cap; a group that becomes mixed at the cap and runs on to 64 pages; the
//!   fill share over `R × 4,096`.
//! - Rules 1, 2 and 4 on their own.
//!
//! The API is documented at the top of `g1_differential.rs`.
//!
//! Not covered here: "a table built at one `(tie_min_fill, S, R)` is read,
//! and passed through by compaction, by a store configured with another".
//! The page parser takes only `(C, O)` ([`TableContext`]), so a reader has
//! no `(tie_min_fill, S, R)` to differ in; every region below is read with
//! the same context whatever numbers built it. Passthrough is G7's.

mod g1_util;

use g1_util::named;
use g1_util::*;

#[test]
fn tie_min_fill_partitions() {
    named::tie_min_fill_partitions();
}

#[test]
fn fill_share_payload_alone_decides() {
    named::fill_share_alone(0);
}

#[test]
fn fill_share_run_alone_decides() {
    named::fill_share_alone(1);
}

#[test]
fn fill_share_n_alone_decides() {
    named::fill_share_alone(2);
}

#[test]
fn run_cap_partitions() {
    named::run_cap_partitions();
}

#[test]
fn rule_2_closes_at_256_entries() {
    // Empty values under short keys: n reaches 256 before the payload fills.
    let mut m = Model::default();
    for i in 0..300u32 {
        m.put(&i.to_be_bytes(), 7, Kind::Value, &[]);
    }
    for c in [0usize, 512] {
        let sizes = named::partition_matches(&m, &cfg_co(c, 0), &format!("n cap C={c}"));
        assert_eq!(sizes, vec![256, 44], "rule 2 at C = {c}");
    }
}

#[test]
fn rule_4_closes_at_64_run_pages() {
    // 8,000 B run values: 32 per group (63 run pages); a 33rd would pass 64.
    let m = lens_model(&[8000; 70], 0x8000);
    let sizes = named::partition_matches(&m, &cfg_co(0, 0), "8,000 B");
    assert_eq!(sizes, vec![32, 32, 6], "rule 4 with 8,000 B values");
    let r = build(&m, &cfg_co(0, 0), "8,000 B");
    assert_eq!(hdr(&r.pages[0]).run_pages, 63, "63 run pages");
}

#[test]
fn rule_1_counts_rend_and_rhash_in_the_layout() {
    // Inline values sized so that the page fills: the oracle's rule 1
    // includes the rend column and rhash; the partition must match it for
    // pages with and without runs, near the 0xFE8 boundary.
    for seed in seeds(3) {
        let mut rng = SimRng::new(seed ^ 0x0FE8);
        for c in [0usize, 512, 2048] {
            let mut m = Model::default();
            for i in 0..400u32 {
                let len = match rng.below(4) {
                    0 => rng.below(64) as usize,
                    1 => 1 + rng.below(c as u64 + 1) as usize,
                    2 => c + 1 + rng.below(3000) as usize,
                    _ => [0usize, 1, 4095, 4096, 4097][rng.below(5) as usize],
                };
                m.put(
                    format!("r1/{i:05}/{}", rng.below(1000)).as_bytes(),
                    1 + u64::from(i),
                    Kind::Value,
                    &value_bytes(&mut rng, len),
                );
            }
            let es = oracle_entries(&m, &cfg_co(c, 0));
            let (_, closed) = oracle_partition(&es, &cfg_co(c, 0));
            assert!(
                closed.iter().any(|w| w.starts_with("rule 1")),
                "seed {seed} C={c}: test bug: rule 1 never closed a page: {closed:?}"
            );
            named::partition_matches(&m, &cfg_co(c, 0), &format!("seed {seed} rule 1 C={c}"));
        }
    }
}

#[test]
fn tie_rule_needs_16_entries_and_a_shrink_of_more_than_4_bytes() {
    // Shape 3 at 15 and 16 keys per entity under tie 0: the rule fires at an
    // entity boundary only once the page holds 16 entries.
    for per in [15u64, 16, 17] {
        let m = entity_model(per, 20, 100);
        let c = cfg(0, 0, 0, 0, 2);
        let sizes = named::partition_matches(&m, &c, &format!("tie 0, {per}/entity"));
        if per >= 16 {
            assert_eq!(
                sizes[0] as u64, per,
                "tie 0, {per}/entity: the first page holds one entity"
            );
        } else {
            assert!(
                sizes[0] as u64 > per,
                "tie 0, 15/entity: 15 entries do not trigger the rule: {sizes:?}"
            );
        }
    }
    // Keys whose prefix shrinks by exactly 4 bytes never trigger it.
    let mut m = Model::default();
    for g in 0..6u32 {
        for j in 0..20u32 {
            // At each group boundary cp_len shrinks from "grp/0G:00" (9
            // bytes) to "grp/0" (5): exactly 4, so rule 3 never fires.
            m.put(
                format!("grp/{g:02}:{j:04}").as_bytes(),
                1,
                Kind::Value,
                b"v",
            );
        }
    }
    let sizes = named::partition_matches(&m, &cfg(1024, 0, 0, 0, 2), "tie: 4-byte shrink");
    assert_eq!(
        sizes,
        vec![120],
        "a shrink of exactly 4 bytes does not close"
    );
}

#[test]
fn close_rules_random_writer_numbers_match_the_oracle() {
    for seed in seeds(3) {
        let mut rng = SimRng::new(seed ^ 0xC105E);
        for case in 0..16 {
            let c = [0usize, 0, 64, 512, 1024][rng.below(5) as usize];
            let tie = [0u8, 25, 50, 75, 100][rng.below(5) as usize];
            let s = [0usize, 64, 128, 512, 4096][rng.below(5) as usize];
            let r = [1usize, 2, 3, 5, 64][rng.below(5) as usize];
            let per = [4u64, 16, 24, 64, 150][rng.below(5) as usize];
            let len = [0usize, 16, 64, 100, 128, 129, 300, 1500, 4500][rng.below(9) as usize];
            let m = entity_model(per, (800 / per).max(3), len);
            let co = cfg(c, 0, tie, s, r);
            named::partition_matches(
                &m,
                &co,
                &format!("seed {seed} case {case}: {per}/entity {len} B {co:?}"),
            );
        }
    }
}

#[test]
fn the_parser_checks_no_close_decision() {
    // §1.8 "What the parser does not check": a page emptier than any rule
    // would leave it is valid. The oracle's encoder writes each entry in its
    // own key page (one-entry groups), and the walk must read it.
    let m = lens_model(&[10, 100, 1000, 5000, 0], 11);
    let c = cfg_co(0, 0);
    let es = oracle_entries(&m, &c);
    let seed = seed_of(&ID);
    let mut pages: Vec<PageBuf> = Vec::new();
    let mut refs = Vec::new();
    for e in &es {
        let p = pages.len() as u32;
        let (kp, run) = encode_key_page(std::slice::from_ref(e), false, p, ID.object_id, seed);
        let h = hdr(&kp);
        refs.push(GroupRef {
            page: p,
            run: h.run_pages as u8,
            front: h.vheap_off.div_ceil(64) as u8,
            last_key: e.key.clone(),
            last_seq: e.seq,
        });
        pages.push(kp);
        for ch in run.chunks(PAGE_SIZE) {
            let mut pg = [0u8; PAGE_SIZE];
            pg[..ch.len()].copy_from_slice(ch);
            pages.push(pg);
        }
    }
    let meta = Meta {
        identity: ID,
        cutoffs: cut(0, 0),
        key_pages: es.len() as u32,
        group_pages: pages.len() as u32,
        large_pages: 0,
    };
    let got = read_all(&pages, meta, &refs);
    assert!(got.is_ok(), "one entry per group must read: {got:?}");
}
