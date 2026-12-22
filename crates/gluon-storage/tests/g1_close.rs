//! When the group builder closes a key page. It closes the open page before the
//! next entry when one of five rules says so:
//!
//! 1. the page's layout would pass its 4,072-byte payload;
//! 2. it would hold more than 256 entries;
//! 3. the tie rule: the next key starts a new entity (the common prefix
//!    shrinks by more than 4 bytes) and the page is at least `tie_min_fill`
//!    percent full by one of its three fill shares: payload, run, entries;
//! 4. its run would pass 64 pages;
//! 5. the small-value run cap: a group whose run values are all at most `S`
//!    bytes would pass `R` run pages.
//!
//! The partition into key pages must equal a greedy oracle
//! (`g1_util::oracle_partition`, all five rules and the three fill shares with
//! `run_limit = R × 4,096` while rule 5 can apply), every region must read
//! back, and each page's bytes must equal the oracle's.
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
//! A table built at one `(tie_min_fill, S, R)` can be read by a store
//! configured with another: the page parser takes only `(C, O)`
//! ([`TableContext`]), so a reader has no `(tie_min_fill, S, R)` to differ in,
//! and every region below is read with the same context whatever numbers built
//! it.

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
    // A page emptier than any close rule would leave it is valid. The oracle's
    // encoder writes each entry in its own key page (one-entry groups), and the
    // walk must read it.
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

// ───────────────────────────── each fill share at exact equality ─────────────────────────────
//
// The tie rule tests each share with `≥`. The cases below put the open page at
// exactly `p` percent of one share (and below `p` of the other two) when
// the tie rule's entity boundary arrives, so the page closes there; one
// unit less and it runs on. Each partition is checked against the oracle
// and spelled out.

/// Keys `entity-aaaa/0000`, `entity-aaaa/0001`, ... with values of
/// `a_lens`, then `entity-bbbb/0000`, ... with values of `b_lens`, all at
/// seq 7. Within an entity a page's common prefix shrinks by at most one
/// byte per key; at the boundary it shrinks to `entity-` (7 bytes), by more
/// than 4, so the tie rule can close there and nowhere else.
fn boundary_model(a_lens: &[usize], b_lens: &[usize]) -> Model {
    let mut rng = SimRng::new(0xB0_0DA2);
    let mut m = Model::default();
    for (e, lens) in [("aaaa", a_lens), ("bbbb", b_lens)] {
        for (j, &len) in lens.iter().enumerate() {
            m.put(
                format!("entity-{e}/{j:04}").as_bytes(),
                7,
                Kind::Value,
                &value_bytes(&mut rng, len),
            );
        }
    }
    m
}

/// The open page at the boundary (entity a's entries) and its fill shares.
fn shares_at_boundary(m: &Model, c: &BuilderConfig, a: usize) -> (Offs, [bool; 3]) {
    let es = oracle_entries(m, c);
    let open = &es[..a];
    (layout(open), fill_shares(open, c))
}

#[test]
fn fill_share_payload_at_exactly_tie_min_fill() {
    // C = 1,024, S = 0, tie 50: 20 inline values, the last sized so that
    // the open page's layout ends at 2,036 bytes, exactly 50% of 4,072.
    let c = cfg(1024, 0, 50, 0, 2);
    let mut a = vec![80usize; 20];
    let (lo, _) = shares_at_boundary(&boundary_model(&a, &[]), &c, 20);
    a[19] = (80 + PAYLOAD_END / 2)
        .checked_sub(lo.end)
        .expect("test bug: page already past 50%");
    for (end, want) in [
        (PAYLOAD_END / 2, vec![20, 10]),
        (PAYLOAD_END / 2 - 1, vec![30]),
    ] {
        let mut lens = a.clone();
        lens[19] -= PAYLOAD_END / 2 - end;
        let m = boundary_model(&lens, &[80; 10]);
        let (lo, shares) = shares_at_boundary(&m, &c, 20);
        assert_eq!(lo.end, end, "test bug: layout end");
        assert_eq!(lo.n, 20, "test bug: n");
        assert_eq!(
            shares,
            [end == PAYLOAD_END / 2, false, false],
            "test bug: shares at end {end}"
        );
        let sizes = named::partition_matches(&m, &c, &format!("payload share, end {end}"));
        assert_eq!(
            sizes, want,
            "payload share: layout end {end} of 4,072 at tie 50"
        );
    }
}

#[test]
fn fill_share_run_at_exactly_tie_min_fill() {
    // C = 0, S = 0, tie 50: 16 run values of 8,192 B, a run of 131,072
    // bytes, exactly 50% of 262,144. One byte less and the page runs on.
    let c = cfg(0, 0, 50, 0, 2);
    for (first, want) in [(8192usize, vec![16, 4]), (8191, vec![20])] {
        let mut a = vec![8192usize; 16];
        a[0] = first;
        let m = boundary_model(&a, &[8192; 4]);
        let (lo, shares) = shares_at_boundary(&m, &c, 16);
        assert_eq!(lo.run_len, 15 * 8192 + first, "test bug: run length");
        assert_eq!(
            shares,
            [false, first == 8192, false],
            "test bug: shares with a first value of {first} B"
        );
        let sizes = named::partition_matches(&m, &c, &format!("run share, run {}", lo.run_len));
        assert_eq!(
            sizes, want,
            "run share: a run of {} bytes of 262,144 at tie 50",
            lo.run_len
        );
    }
}

#[test]
fn fill_share_n_at_exactly_tie_min_fill() {
    // Empty values, S = 0, tie 50: 128 entries are exactly 50% of 256;
    // 127 are not.
    let c = cfg(1024, 0, 50, 0, 2);
    for (a, want) in [(128usize, vec![128, 10]), (127, vec![137])] {
        let m = boundary_model(&vec![0; a], &[0; 10]);
        let (_, shares) = shares_at_boundary(&m, &c, a);
        assert_eq!(
            shares,
            [false, false, a == 128],
            "test bug: shares at n = {a}"
        );
        let sizes = named::partition_matches(&m, &c, &format!("n share, n = {a}"));
        assert_eq!(sizes, want, "n share: {a} entries of 256 at tie 50");
    }
}

#[test]
fn fill_share_run_limit_is_r_pages_while_every_run_value_is_at_most_s() {
    // C = 0, (S, R) = (128, 2), tie 50: 40 run values of exactly S = 128 B,
    // a run of 5,120 bytes. Rule 5 can still apply (every RunValue ≤ S), so
    // the run share is over R × 4,096 = 8,192 bytes: 62.5%, and the page
    // closes at the boundary. With 129 B values rule 5 cannot apply, the
    // share is over 262,144 bytes, and the page runs on.
    for (len, want) in [(128usize, vec![40, 10]), (129, vec![50])] {
        let c = cfg(0, 0, 50, 128, 2);
        let m = boundary_model(&[len; 40], &[len; 10]);
        let es = oracle_entries(&m, &c);
        assert_eq!(
            rule5_live(&es[..40], &c),
            len == 128,
            "test bug: rule 5 live with {len} B values"
        );
        let (_, shares) = shares_at_boundary(&m, &c, 40);
        assert_eq!(
            shares,
            [false, len == 128, false],
            "test bug: shares with {len} B values"
        );
        let sizes = named::partition_matches(&m, &c, &format!("run limit, {len} B values"));
        assert_eq!(sizes, want, "run limit with run values of {len} B, S = 128");
    }
}
