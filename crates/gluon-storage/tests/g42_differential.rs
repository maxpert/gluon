//! Slice 042, acceptance 2: the verifier as it is on `main` at `434e670`
//! (frozen in `g42_util/reference.rs`) against the public verification
//! path, at every SIMD level this CPU supports, on built, random and
//! mutated pages: the same accept or reject (every rejection
//! `Error::Corruption`, never a panic), the same layout and the same
//! collected keys.
//!
//! - **Key pages** through `validate_key_page` and
//!   `KeyPageView::parse_with_kernels` (`g42_util::judge_key`): the layout
//!   through every accessor of the view, each entry against G1's decode
//!   and the reference's collected key, `wanted_pages`, and every run page
//!   through `verify_run_page` (`rhash`).
//! - **Index pages** at levels 0 to 2 through `page::index::descend` at
//!   every level and `parse_index_page` (`g42_util::judge_index`).
//! - **Collected keys** (`KeyCollect`, index level 0): a table's
//!   `group_last` after `Table2::open_with_kernels`, against the
//!   reference's keys of its level 0 pages, also after mutating one.
//!
//! The corpus has head ties (keys whose first 4 bytes past the prefix are
//! equal), shared prefixes of 0 to 64 bytes (also all `FF`), `n` = 1 and
//! 256, every `seq_w`, `MAX_SEQ`, old versions, `CONT_PREV`, tombstones,
//! runs, large references and every `(C, O)` shape; each page is then
//! mutated: a single byte anywhere (resealed, or not), a column entry
//! stepped, a header field stepped, and run pages flipped, swapped or
//! padded with `rhash` matching.
//!
//! `gluon-storage` has no `proptest` dev-dependency (`Cargo.toml` is
//! outside the slice), so the random corpus is seeded `SimRng`, as every
//! other page test here. Env: `GLUON_G42_SEEDS` (default per test) or
//! `GLUON_G42_SEED` to replay one; `GLUON_G42_PAGES` (default 60) pages and
//! `GLUON_G42_MUTATIONS` (default 100) mutations per page per seed.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g42_util;

use g2_util::{dense_model, edge_model, long_tie_model, run_edge_models, versions_model};
use g42_util::*;

fn pages_per_seed() -> usize {
    env_count("GLUON_G42_PAGES", 60) as usize
}

fn mutations_per_page() -> usize {
    env_count("GLUON_G42_MUTATIONS", 100) as usize
}

/// Whether two consecutive entries share their 4 stored head bytes with
/// all 4 valid (a head tie the order check must break on the suffix).
fn has_head_tie(page: &PageBuf) -> bool {
    let h = hdr(page);
    (1..h.n).any(|i| {
        let at = |i: usize| 0x80 + 128 * (i / 16) + 4 * (i % 16);
        let valid = |i: usize| (page[kinds_at(i)] >> 3) & 7 == 0;
        valid(i - 1) && valid(i) && page[at(i - 1)..at(i - 1) + 4] == page[at(i)..at(i) + 4]
    })
}

// ───────────────────────────── built pages ─────────────────────────────

#[test]
fn built_pages_same_verdict_layout_and_keys() {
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
            &format!("{shape:?} C=1024"),
            &random_model(6, shape, 200, 1024, 1024, true),
            cfg_co(1024, 1024),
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
    assert!(cases.len() >= 40, "test bug: {} built pages", cases.len());
    let mut full = false;
    for c in &cases {
        assert!(
            judge_case(c, &|| c.name.clone()),
            "{}: a built page is rejected",
            c.name
        );
        full |= hdr(&c.page).n == 256;
    }
    assert!(full, "test bug: no built page holds 256 entries");
}

// ───────────────────────────── random key pages ─────────────────────────────

/// What the random corpus covered, asserted after the run.
#[derive(Default, Debug)]
struct Cover {
    pages: usize,
    n1: usize,
    n256: usize,
    seq_w: [usize; 9],
    runs: usize,
    ties: usize,
    prefix_33: usize,
    prefix_64: usize,
    large: usize,
    versions: usize,
    cont_prev: usize,
    accepted_mutants: usize,
    rejected_mutants: usize,
}

impl Cover {
    fn page(&mut self, b: &PageBuf) {
        let h = hdr(b);
        self.pages += 1;
        self.n1 += usize::from(h.n == 1);
        self.n256 += usize::from(h.n == 256);
        self.seq_w[h.seq_w.min(8)] += 1;
        self.runs += usize::from(h.run_pages > 0);
        self.ties += usize::from(has_head_tie(b));
        self.prefix_33 += usize::from(h.cp >= 33);
        self.prefix_64 += usize::from(h.cp >= 64);
        self.large += usize::from(h.flags & HAS_LARGE != 0);
        self.versions += usize::from(h.flags & UNIQUE_KEYS == 0);
        self.cont_prev += usize::from(h.flags & CONT_PREV != 0);
    }

    fn check(&self, what: &str) {
        let ok = self.n1 > 0
            && self.n256 > 0
            && [0, 1, 2, 4, 8].iter().all(|&w| self.seq_w[w] > 0)
            && self.runs > 0
            && self.ties > 0
            && self.prefix_33 > 0
            && self.prefix_64 > 0
            && self.versions > 0
            && self.cont_prev > 0
            && self.accepted_mutants > 0
            && self.rejected_mutants > 0;
        assert!(ok, "{what}: test bug: the corpus misses a shape: {self:?}");
    }
}

#[test]
fn random_key_pages_and_mutations_same_verdict() {
    let mut cover = Cover::default();
    for seed in g42_seeds(4) {
        let mut rng = SimRng::new(seed ^ 0x0042_0001);
        for p in 0..pages_per_seed() {
            let (_, c) = gen_key_page(&mut rng, &format!("seed {seed} page {p}"));
            cover.page(&c.page);
            assert!(
                judge_case(&c, &|| c.name.clone()),
                "{}: test bug: a generated page is rejected",
                c.name
            );
            for m in 0..mutations_per_page() {
                let (desc, b) = mutate(&mut rng, &c.page, c.ctx.seed);
                let ok = judge_key(&b, c.page_no, &c.ctx, &c.run, &|| {
                    format!("{}: mutation {m}: {desc}", c.name)
                });
                if ok {
                    cover.accepted_mutants += 1;
                } else {
                    cover.rejected_mutants += 1;
                }
            }
            if !c.run.is_empty() {
                run_page_mutations(&mut rng, &c);
            }
        }
    }
    if std::env::var("GLUON_G42_SEED").is_err() {
        cover.check("random key pages");
    }
}

/// The run pages of `c`: one byte flipped, two pages swapped, and a
/// padding byte set with `rhash` recomputed (the key page resealed, so it
/// stays valid and only the run page is wrong).
fn run_page_mutations(rng: &mut SimRng, c: &PageCase) {
    let rp = c.run.len();
    let mut run = c.run.clone();
    let j = below(rng, rp);
    let at = below(rng, PAGE_SIZE);
    run[j][at] ^= 1 << below(rng, 8);
    judge_key(&c.page, c.page_no, &c.ctx, &run, &|| {
        format!("{}: run page {j} byte {at} flipped", c.name)
    });
    if rp >= 2 {
        let mut run = c.run.clone();
        let (a, b) = (below(rng, rp), below(rng, rp));
        run.swap(a, b);
        judge_key(&c.page, c.page_no, &c.ctx, &run, &|| {
            format!("{}: run pages {a} and {b} swapped", c.name)
        });
    }
    let h = hdr(&c.page);
    let run_len = le32(&c.page, h.rend_off + 4 * (h.n - 1)) as usize;
    let tail = run_len - PAGE_SIZE * (rp - 1);
    if tail < PAGE_SIZE {
        let mut run = c.run.clone();
        let at = tail + below(rng, PAGE_SIZE - tail);
        run[rp - 1][at] = 1 + below(rng, 255) as u8;
        let mut page = c.page;
        put64(
            &mut page,
            h.rhash_off + 8 * (rp - 1),
            run_hash(&run[rp - 1]),
        );
        reseal(&mut page, c.ctx.seed);
        assert!(
            judge_key(&page, c.page_no, &c.ctx, &run, &|| {
                format!("{}: run padding byte {at} set, rhash matching", c.name)
            }),
            "{}: test bug: the resealed key page is rejected",
            c.name
        );
    }
}

/// Profiles of the pages swept byte by byte.
fn sweep_profiles() -> Vec<Profile> {
    let base = Profile {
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
    vec![
        Profile {
            n: 1,
            seq_w: 0,
            versions: false,
            prefix: 0,
            ..base
        },
        Profile {
            n: 256,
            seq_w: 1,
            versions: true,
            prefix: 64,
            prefix_ff: true,
            rest: Rest::Short,
            runs: false,
            large: false,
            ..base
        },
        base,
        Profile {
            rest: Rest::Edge,
            seq_w: 8,
            prefix: 17,
            cont_prev: true,
            cont_next: true,
            co: (0, 0),
            ..base
        },
        Profile {
            rest: Rest::Long,
            seq_w: 4,
            prefix: 64,
            n: 12,
            co: (2048, 2048),
            ..base
        },
    ]
}

#[test]
fn every_byte_resealed_same_verdict() {
    for seed in g42_seeds(1) {
        let mut rng = SimRng::new(seed ^ 0x0042_0002);
        for (pi, p) in sweep_profiles().iter().enumerate() {
            let (_, c) = gen_key_page_with(&mut rng, p, &format!("seed {seed} sweep {pi}"));
            assert!(
                judge_case(&c, &|| c.name.clone()),
                "{}: test bug: a generated page is rejected",
                c.name
            );
            for at in 0..0xFF8 {
                for x in [0x01u8, 0x80] {
                    let mut b = c.page;
                    b[at] ^= x;
                    reseal(&mut b, c.ctx.seed);
                    judge_key(&b, c.page_no, &c.ctx, &c.run, &|| {
                        format!(
                            "{}: byte {at:#05x} ({}) ^ {x:#04x}, resealed",
                            c.name,
                            field_name(&c.page, at)
                        )
                    });
                }
            }
        }
    }
}

// ───────────────────────────── index pages ─────────────────────────────

#[test]
fn random_index_pages_and_mutations_same_verdict() {
    let mut cover = Cover::default();
    for seed in g42_seeds(4) {
        let mut rng = SimRng::new(seed ^ 0x0042_0003);
        for p in 0..pages_per_seed() {
            let level = pick(&mut rng, &[0u8, 0, 1, 2]);
            let (_, b, page_no, probes) = gen_index_page(&mut rng, level);
            let name = format!("seed {seed} index page {p} level {level}");
            cover.page(&b);
            assert!(
                judge_index(&b, page_no, level, &probes, &|| name.clone()),
                "{name}: test bug: a generated index page is rejected"
            );
            for m in 0..mutations_per_page() {
                let (desc, mb) = mutate(&mut rng, &b, seed_of(&ID));
                let ok = judge_index(&mb, page_no, level, &probes, &|| {
                    format!("{name}: mutation {m}: {desc}")
                });
                if ok {
                    cover.accepted_mutants += 1;
                } else {
                    cover.rejected_mutants += 1;
                }
            }
            // The same page read at the wrong level.
            let other = if level == 0 { 1 } else { level - 1 };
            assert!(
                !judge_index(&b, page_no, other, &probes, &|| format!(
                    "{name}: read at level {other}"
                )),
                "{name}: accepted at level {other}"
            );
        }
    }
    assert!(
        cover.n1 > 0 && cover.n256 > 0 && cover.ties > 0 && cover.versions > 0,
        "test bug: the index corpus misses a shape: {cover:?}"
    );
    assert!(
        cover.accepted_mutants > 0 && cover.rejected_mutants > 0,
        "test bug: {cover:?}"
    );
}

// ───────────────────────────── collected keys ─────────────────────────────

/// A model whose keys are long (so index level 0 spans pages and levels),
/// share a prefix of 0 to 64 bytes, and tie on their first 4 bytes past
/// it; 1 to 3 versions each.
fn long_key_model(rng: &mut SimRng) -> Model {
    let plen = pick(rng, &[0usize, 4, 17, 64]);
    let prefix = if rng.chance(1, 2) {
        vec![0xFF; plen]
    } else {
        random_bytes(rng, plen)
    };
    let heads: Vec<Vec<u8>> = (0..2).map(|_| random_bytes(rng, 4)).collect();
    let mut m = Model::default();
    let keys = 300 + below(rng, 200);
    for _ in 0..keys {
        let mut k = prefix.clone();
        k.extend_from_slice(&heads[below(rng, 2)]);
        let tail = 40 + below(rng, 400);
        k.extend(random_bytes(rng, tail));
        let versions = 1 + below(rng, 3) as u64;
        let top = 1000 + rng.below(1_000_000);
        for v in 0..versions {
            let len = below(rng, 24);
            m.put(&k, top - v, Kind::Value, &value_bytes(rng, len));
        }
    }
    m
}

/// The reference's `(key, seq)` of every level 0 entry, in order, or the
/// first level 0 page it rejects.
fn ref_level0(pages: &[PageBuf], l0: &[u32]) -> Result<Vec<(Vec<u8>, Seq)>, u32> {
    let role = RefRole::Index {
        object_id: ID.object_id,
        seed: seed_of(&ID),
        level: 0,
    };
    let mut out = Vec::new();
    for &p in l0 {
        let b = &pages[p as usize];
        let r = ref_check(b, p, &role).map_err(|_| p)?;
        for (i, k) in r.keys.iter().enumerate() {
            out.push((k.clone(), ref_seq(b, &r.layout, i)));
        }
    }
    Ok(out)
}

/// Opens `pages` at every level and compares `group_last` with the
/// reference's level 0 when the reference accepts every level 0 page;
/// otherwise open must fail with `Corruption`. A table the reference
/// accepts may still fail another rule at open (`Corruption`), unless
/// `must_open`.
fn judge_level0(pages: &[PageBuf], l0: &[u32], must_open: bool, what: &dyn Fn() -> String) -> bool {
    let want = ref_level0(pages, l0);
    for k in levels() {
        let lv = k.level();
        let got = g3a_util::open_pages(pages, ID, k);
        if must_open && let Err(e) = &got {
            panic!("{}: level {lv}: open: {e:?}", what());
        }
        match (&want, &got) {
            (Err(p), Ok(_)) => panic!(
                "{}: level {lv}: the reference rejects level 0 page {p}, open accepts",
                what()
            ),
            // Slice FMT-A: `UnsupportedVersion` only if an index page is a
            // newer build's (open may meet another fault first).
            (_, Err(e)) => assert!(
                matches!(e, Error::Corruption(_))
                    || fmta_util::is_unsupported(e)
                        && (0..).zip(pages).any(|(p, b)| fmta_util::newer_page(
                            b,
                            p,
                            ID.object_id,
                            seed_of(&ID),
                            2
                        )),
                "{}: level {lv}: open: not Corruption: {e:?}",
                what()
            ),
            (Ok(keys), Ok(t)) => {
                assert_eq!(
                    t.footer().key_pages as usize,
                    keys.len(),
                    "{}: level {lv}: key_pages",
                    what()
                );
                for (ord, (k, s)) in keys.iter().enumerate() {
                    let got = t.group_last(ord as u32);
                    assert_eq!(
                        got,
                        Some((k.as_slice(), *s)),
                        "{}: level {lv}: group_last({ord}), the collected key",
                        what()
                    );
                }
            }
        }
    }
    want.is_ok()
}

#[test]
fn collected_level0_keys_equal_the_reference() {
    let mut multi = false;
    for seed in g42_seeds(3) {
        let mut rng = SimRng::new(seed ^ 0x0042_0004);
        let m = long_key_model(&mut rng);
        let name = format!("seed {seed}");
        let (pages, meta) =
            g3a_util::build_pages(&m, &g3a_util::topts_co(512, 0), ID, scalar(), &name);
        let f = &meta.footer;
        let l0: Vec<u32> = (f.index_first..f.index_first + f.index_pages)
            .filter(|&p| pages[p as usize][0x09] == 0)
            .collect();
        multi |= l0.len() >= 2 && f.index_levels >= 2;
        assert!(
            judge_level0(&pages, &l0, true, &|| name.clone()),
            "{name}: test bug: the reference rejects a built level 0"
        );
        for mi in 0..mutations_per_page() {
            let p = l0[below(&mut rng, l0.len())];
            let (desc, b) = mutate(&mut rng, &pages[p as usize], seed_of(&ID));
            let mut mp = pages.clone();
            mp[p as usize] = b;
            judge_level0(&mp, &l0, false, &|| {
                format!("{name}: mutation {mi} of level 0 page {p}: {desc}")
            });
        }
    }
    if std::env::var("GLUON_G42_SEED").is_err() {
        assert!(
            multi,
            "test bug: no table with two level 0 pages and two levels"
        );
    }
}
