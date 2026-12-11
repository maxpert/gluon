//! Slice 027: the cold-read model for experiment V2, on tiny tables whose
//! answers are worked out by hand from design 04 §2.4 and §3.2 ("Cold path"):
//!
//! - a cold `get` of an inline value is 1 read; of a run value, 2 dependent
//!   reads (key page, then the value's run pages as one read);
//! - with the key page cached, a run value costs 1 read;
//! - a cold key page whose group has `run_pages ≤ gap` is read with its
//!   whole group;
//! - `Key` frames are protected within `key_share_pages`.
//!
//! The model's eviction order among unprotected frames is left to the
//! implementation (§2.4 says S3-FIFO), so no case here depends on it.

mod groups_util;

use groups_util::*;

fn cost(reads: u32, pages: u32) -> GetCost {
    GetCost {
        found: true,
        reads,
        pages,
    }
}

/// "k0".."k3" with 1,500-byte values at C = 1,024: one key page at 0 and
/// two run pages; `rend` = [1500, 3000, 4500, 6000]. k2 straddles the two
/// run pages.
fn table_a() -> GroupTable {
    let mut rng = SimRng::new(0xA);
    let mut m = Model::default();
    for i in 0..4u64 {
        m.put(
            format!("k{i}").as_bytes(),
            1 + i,
            Kind::Value,
            &value_bytes(&mut rng, 1500),
        );
    }
    let t = build(&m, 1024, 0, "table_a");
    assert_eq!(t.meta.group_pages, 3, "table_a: group_pages");
    let b = t.pages[0].bytes();
    let h = hdr(b);
    assert_eq!(h.run_pages, 2, "table_a: run_pages");
    let ends: Vec<u32> = (0..4).map(|i| rend(b, &h, i)).collect();
    assert_eq!(ends, vec![1500, 3000, 4500, 6000], "table_a: rend");
    t
}

fn run_gets(model: &mut ColdReadModel<'_>, keys: &[&str], want: &[GetCost], ctx: &str) {
    for (k, w) in keys.iter().zip(want) {
        let got = model
            .get(k.as_bytes())
            .unwrap_or_else(|e| panic!("{ctx}: get({k}): {e}"));
        assert_eq!(got, *w, "{ctx}: get({k})");
    }
}

const KEYS_A: [&str; 4] = ["k0", "k1", "k2", "k3"];

#[test]
fn no_cache_inline_is_one_read_run_is_two() {
    let t = table_a();
    let cfg = CacheConfig {
        budget_pages: 0,
        key_share_pages: 0,
        gap: 0,
    };
    let mut m = ColdReadModel::new(&t, cfg).expect("model");
    let want = [cost(2, 2), cost(2, 2), cost(2, 3), cost(2, 2)];
    run_gets(&mut m, &KEYS_A, &want, "table_a, budget 0, round 1");
    run_gets(&mut m, &KEYS_A, &want, "table_a, budget 0, round 2");
    let s = m.stats();
    assert_eq!(
        (s.gets, s.hits, s.reads, s.pages_read),
        (8, 8, 16, 18),
        "table_a, budget 0: stats"
    );
    assert_eq!(s.reads_per_hit(), 2.0, "table_a, budget 0: reads per hit");

    // Inline values: one read per get.
    let mut rng = SimRng::new(0xB);
    let mut mi = Model::default();
    for i in 0..3u64 {
        mi.put(
            format!("i{i}").as_bytes(),
            1 + i,
            Kind::Value,
            &value_bytes(&mut rng, 100),
        );
    }
    let ti = build(&mi, 1024, 0, "inline table");
    assert_eq!(ti.meta.group_pages, 1, "inline table: group_pages");
    let mut m = ColdReadModel::new(&ti, cfg).expect("model");
    run_gets(
        &mut m,
        &["i0", "i1", "i2"],
        &[cost(1, 1); 3],
        "inline table, budget 0",
    );
    assert_eq!(
        m.stats().reads_per_hit(),
        1.0,
        "inline table, budget 0: reads per hit"
    );
}

#[test]
fn warm_key_page_makes_a_run_value_one_read() {
    let t = table_a();
    let cfg = CacheConfig {
        budget_pages: 16,
        key_share_pages: 16,
        gap: 0,
    };
    let mut m = ColdReadModel::new(&t, cfg).expect("model");
    // k0: key page and run page 0. k1: all cached. k2: run page 1 only.
    run_gets(
        &mut m,
        &KEYS_A,
        &[cost(2, 2), cost(0, 0), cost(1, 1), cost(0, 0)],
        "table_a, budget 16, round 1",
    );
    run_gets(
        &mut m,
        &KEYS_A,
        &[cost(0, 0); 4],
        "table_a, budget 16, round 2",
    );
    let s = m.stats();
    assert_eq!(
        (s.gets, s.hits, s.reads, s.pages_read),
        (8, 8, 3, 3),
        "table_a, budget 16: stats"
    );
    assert_eq!(
        s.reads_per_hit(),
        3.0 / 8.0,
        "table_a, budget 16: reads per hit"
    );

    // Inline values: the key page serves every later get.
    let mut rng = SimRng::new(0xB);
    let mut mi = Model::default();
    for i in 0..3u64 {
        mi.put(
            format!("i{i}").as_bytes(),
            1 + i,
            Kind::Value,
            &value_bytes(&mut rng, 100),
        );
    }
    let ti = build(&mi, 1024, 0, "inline table");
    let cfg = CacheConfig {
        budget_pages: 4,
        key_share_pages: 0,
        gap: 0,
    };
    let mut m = ColdReadModel::new(&ti, cfg).expect("model");
    run_gets(
        &mut m,
        &["i0", "i1", "i2"],
        &[cost(1, 1), cost(0, 0), cost(0, 0)],
        "inline table, budget 4",
    );
}

#[test]
fn whole_group_read_when_run_fits_the_gap() {
    let t = table_a();
    let cfg = CacheConfig {
        budget_pages: 16,
        key_share_pages: 16,
        gap: 2,
    };
    let mut m = ColdReadModel::new(&t, cfg).expect("model");
    run_gets(
        &mut m,
        &KEYS_A,
        &[cost(1, 3), cost(0, 0), cost(0, 0), cost(0, 0)],
        "table_a, gap 2",
    );
    // A gap of 1 is below run_pages = 2: the key page is read alone.
    let cfg = CacheConfig { gap: 1, ..cfg };
    let mut m = ColdReadModel::new(&t, cfg).expect("model");
    run_gets(
        &mut m,
        &KEYS_A,
        &[cost(2, 2), cost(0, 0), cost(1, 1), cost(0, 0)],
        "table_a, gap 1",
    );
}

#[test]
fn key_frames_are_protected_within_their_share() {
    // One frame, all of it the key share: the key page stays, run pages
    // cannot be kept, so every get after the first costs one read.
    let t = table_a();
    let cfg = CacheConfig {
        budget_pages: 1,
        key_share_pages: 1,
        gap: 0,
    };
    let mut m = ColdReadModel::new(&t, cfg).expect("model");
    run_gets(
        &mut m,
        &KEYS_A,
        &[cost(2, 2), cost(1, 1), cost(1, 2), cost(1, 1)],
        "table_a, budget 1 = key share, round 1",
    );
    run_gets(
        &mut m,
        &KEYS_A,
        &[cost(1, 1), cost(1, 1), cost(1, 2), cost(1, 1)],
        "table_a, budget 1 = key share, round 2",
    );
    let s = m.stats();
    assert_eq!((s.reads, s.pages_read), (9, 11), "table_a, budget 1: stats");
}

#[test]
fn reads_follow_real_group_positions_and_rend() {
    // 33 values of 8,000 B: group 0 at page 0 with 63 run pages, group 1 at
    // page 64 with 2. With no cache each get is the key page plus one read
    // of the value's pages: [8000 i, 8000 (i + 1)) of its group's run.
    let mut rng = SimRng::new(0xC);
    let mut mm = Model::default();
    for i in 0..33u64 {
        mm.put(
            format!("g{i:03}").as_bytes(),
            1 + i,
            Kind::Value,
            &value_bytes(&mut rng, 8000),
        );
    }
    let t = build(&mm, 1024, 0, "two groups");
    assert_eq!(key_page_numbers(&t), vec![0, 64], "two groups: key pages");
    let cfg = CacheConfig {
        budget_pages: 0,
        key_share_pages: 0,
        gap: 0,
    };
    let mut m = ColdReadModel::new(&t, cfg).expect("model");
    run_gets(
        &mut m,
        &["g032", "g000", "g001", "g031"],
        &[cost(2, 3), cost(2, 3), cost(2, 4), cost(2, 4)],
        "two groups, budget 0",
    );

    // With a gap of 64 the cold key page of group 0 brings its 63 run pages.
    let cfg = CacheConfig {
        budget_pages: 100,
        key_share_pages: 100,
        gap: 64,
    };
    let mut m = ColdReadModel::new(&t, cfg).expect("model");
    run_gets(
        &mut m,
        &["g005", "g010", "g032", "g031"],
        &[cost(1, 64), cost(0, 0), cost(1, 3), cost(0, 0)],
        "two groups, gap 64",
    );
}

#[test]
fn key_share_above_budget_is_invalid() {
    let t = table_a();
    let cfg = CacheConfig {
        budget_pages: 4,
        key_share_pages: 5,
        gap: 0,
    };
    let got = ColdReadModel::new(&t, cfg).map(|_| ());
    assert!(
        is_invalid_argument(&got),
        "key share 5 over budget 4: {got:?}"
    );
}
