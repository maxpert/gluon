//! Slice 042, acceptance 2, direct form (ruling 1 on the red tests): the
//! verifier through its `testing` hook (`page::testing::test_check`)
//! against the frozen verifier of `434e670` (`g42_util::reference`), at
//! every SIMD level this CPU supports: the same accept or reject (every
//! rejection `Error::Corruption`, never a panic), the same `Layout` field
//! for field, and, on index pages, the same collected keys (production
//! collects only on index level 0; ruling 2).
//!
//! The corpus is `g42_util`'s: random key pages and index pages at levels
//! 0 to 2 (head ties, shared prefixes up to 64 bytes, `n` = 1 and 256,
//! every `seq_w`), each mutated, plus the built pages of
//! `g42_differential` and an every-byte sweep. Env as `g42_differential`:
//! `GLUON_G42_SEEDS` / `GLUON_G42_SEED`, `GLUON_G42_PAGES` (default 60),
//! `GLUON_G42_MUTATIONS` (default 100).

mod g1_util;
mod g2_util;
mod g42_util;

use g2_util::{dense_model, edge_model, long_tie_model, run_edge_models, versions_model};
use g42_util::*;
use gluon_storage::page::testing::{TestLayout, test_check};

fn pages_per_seed() -> usize {
    env_count("GLUON_G42_PAGES", 60) as usize
}

fn mutations_per_page() -> usize {
    env_count("GLUON_G42_MUTATIONS", 100) as usize
}

fn same_layout(got: &TestLayout, want: &RefLayout) -> bool {
    got.page_no == want.page_no
        && got.flags == want.flags
        && got.n == want.n
        && got.cp == want.cp
        && got.seq_w == want.seq_w
        && got.seq_off == want.seq_off
        && got.vend_off == want.vend_off
        && got.rend_off == want.rend_off
        && got.rhash_off == want.rhash_off
        && got.kheap_off == want.kheap_off
        && got.kheap_len == want.kheap_len
        && got.vheap_off == want.vheap_off
        && got.run_pages == want.run_pages
        && got.run_len == want.run_len
        && got.seq_base == want.seq_base
        && got.all_run == Some(want.all_run)
}

/// One page through the hook at every level against the reference; a key
/// page when `index_level` is `None`. Returns whether the reference
/// accepted.
fn judge(
    page: &PageBuf,
    page_no: u32,
    ctx: &TableContext,
    index_level: Option<u8>,
    what: &dyn Fn() -> String,
) -> bool {
    let role = match index_level {
        None => RefRole::Key(*ctx),
        Some(level) => RefRole::Index {
            object_id: ctx.object_id,
            seed: ctx.seed,
            level,
        },
    };
    let want = no_panic(|| ref_check(page, page_no, &role))
        .unwrap_or_else(|p| panic!("{}: test bug: the reference panicked: {p}", what()));
    let collect = index_level.is_some();
    for k in levels() {
        let lv = k.level();
        let got = no_panic(|| test_check(page, page_no, ctx, index_level, k, collect))
            .unwrap_or_else(|p| panic!("{}: level {lv}: test_check panicked: {p}", what()));
        match (&got, &want) {
            (Ok((l, keys)), Ok(r)) => {
                assert!(
                    same_layout(l, &r.layout),
                    "{}: level {lv}: layout {l:?}, the reference's {:?}",
                    what(),
                    r.layout
                );
                if collect {
                    assert_eq!(
                        keys.as_ref(),
                        Some(&r.keys),
                        "{}: level {lv}: collected keys",
                        what()
                    );
                }
            }
            (Err(e), Err(_)) => {
                let ty = if index_level.is_some() { 2 } else { 1 };
                let newer = fmta_util::newer_page(page, page_no, ctx.object_id, ctx.seed, ty);
                fmta_util::check_refusal(e, newer, &format!("{}: level {lv}", what()));
            }
            _ => panic!(
                "{}: level {lv}: test_check says {:?}, the reference says {:?}",
                what(),
                got.as_ref().map(|_| ()),
                want.as_ref().map(|_| ())
            ),
        }
    }
    want.is_ok()
}

/// The context an index page is judged under (only `object_id` and `seed`
/// are read for an index page).
fn index_tctx() -> TableContext {
    TableContext {
        object_id: ID.object_id,
        seed: seed_of(&ID),
        cutoffs: cut(0, 0),
        group_pages: u32::MAX,
        large_pages: 0,
        ilv: false,
        codec: gluon_storage::page::CodecContext::NONE,
    }
}

#[test]
fn built_pages_same_layout() {
    let mut cases = Vec::new();
    let mut add = |name: &str, m: &Model, c: BuilderConfig| {
        let r = build(m, &c, name);
        cases.extend(region_cases(name, &r, &c));
    };
    let (m, c, _) = g1_util::named::t_mix();
    add("t_mix", &m, c);
    for shape in SHAPES {
        add(
            &format!("{shape:?} C=0"),
            &random_model(5, shape, 300, 0, 0, true),
            cfg_co(0, 0),
        );
        add(
            &format!("{shape:?} C=512"),
            &random_model(7, shape, 300, 512, 0, true),
            cfg_co(512, 0),
        );
    }
    add("300 versions", &versions_model(0), cfg_co(512, 0));
    add("edge keys", &edge_model(1024, 0), cfg_co(1024, 0));
    add("dense 256", &dense_model(), cfg_co(0, 0));
    add("long tie run", &long_tie_model(), cfg_co(0, 0));
    for (name, m) in run_edge_models() {
        add(&name, &m, cfg_co(0, 0));
    }
    assert!(cases.len() >= 30, "test bug: {} built pages", cases.len());
    for c in &cases {
        assert!(
            judge(&c.page, c.page_no, &c.ctx, None, &|| c.name.clone()),
            "{}: a built page is rejected",
            c.name
        );
    }
}

#[test]
fn random_key_pages_and_mutations_same_layout() {
    let (mut acc, mut rej) = (0usize, 0usize);
    for seed in g42_seeds(4) {
        let mut rng = SimRng::new(seed ^ 0x0042_1001);
        for p in 0..pages_per_seed() {
            let (_, c) = gen_key_page(&mut rng, &format!("seed {seed} page {p}"));
            assert!(
                judge(&c.page, c.page_no, &c.ctx, None, &|| c.name.clone()),
                "{}: test bug: a generated page is rejected",
                c.name
            );
            for m in 0..mutations_per_page() {
                let (desc, b) = mutate(&mut rng, &c.page, c.ctx.seed);
                if judge(&b, c.page_no, &c.ctx, None, &|| {
                    format!("{}: mutation {m}: {desc}", c.name)
                }) {
                    acc += 1;
                } else {
                    rej += 1;
                }
            }
        }
    }
    assert!(
        acc > 0 && rej > 0,
        "test bug: {acc} accepted, {rej} rejected"
    );
}

#[test]
fn random_index_pages_and_mutations_same_layout_and_keys() {
    let ctx = index_tctx();
    let (mut acc, mut rej) = (0usize, 0usize);
    for seed in g42_seeds(4) {
        let mut rng = SimRng::new(seed ^ 0x0042_1002);
        for p in 0..pages_per_seed() {
            let level = pick(&mut rng, &[0u8, 0, 1, 2]);
            let (_, b, page_no, _) = gen_index_page(&mut rng, level);
            let name = format!("seed {seed} index page {p} level {level}");
            assert!(
                judge(&b, page_no, &ctx, Some(level), &|| name.clone()),
                "{name}: test bug: a generated index page is rejected"
            );
            let other = if level == 0 { 1 } else { level - 1 };
            assert!(
                !judge(&b, page_no, &ctx, Some(other), &|| format!(
                    "{name}: read at level {other}"
                )),
                "{name}: accepted at level {other}"
            );
            // The page read as a key page.
            judge(&b, page_no, &ctx, None, &|| {
                format!("{name}: as a key page")
            });
            for m in 0..mutations_per_page() {
                let (desc, mb) = mutate(&mut rng, &b, ctx.seed);
                if judge(&mb, page_no, &ctx, Some(level), &|| {
                    format!("{name}: mutation {m}: {desc}")
                }) {
                    acc += 1;
                } else {
                    rej += 1;
                }
            }
        }
    }
    assert!(
        acc > 0 && rej > 0,
        "test bug: {acc} accepted, {rej} rejected"
    );
}

#[test]
fn every_byte_resealed_same_layout() {
    let ctx = index_tctx();
    for seed in g42_seeds(1) {
        let mut rng = SimRng::new(seed ^ 0x0042_1003);
        let p = Profile {
            n: 40,
            prefix: 5,
            prefix_ff: false,
            rest: Rest::Tie,
            seq_w: 2,
            versions: true,
            co: (100, 0),
            tombstones: true,
            runs: true,
            large: true,
            cont_prev: false,
            cont_next: false,
        };
        let (_, c) = gen_key_page_with(&mut rng, &p, &format!("seed {seed} sweep"));
        let (_, ib, ipage_no, _) = gen_index_page(&mut rng, 0);
        for at in 0..0xFF8 {
            for x in [0x01u8, 0x80] {
                let mut b = c.page;
                b[at] ^= x;
                reseal(&mut b, c.ctx.seed);
                judge(&b, c.page_no, &c.ctx, None, &|| {
                    format!("{}: byte {at:#05x} ^ {x:#04x}, resealed", c.name)
                });
                let mut b = ib;
                b[at] ^= x;
                reseal(&mut b, ctx.seed);
                judge(&b, ipage_no, &ctx, Some(0), &|| {
                    format!("seed {seed} index sweep: byte {at:#05x} ^ {x:#04x}, resealed")
                });
            }
        }
    }
}
