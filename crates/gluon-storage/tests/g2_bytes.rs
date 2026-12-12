//! Slice 035 (G2), acceptance 1: byte identity. At every level this CPU
//! supports (iterated inside each test), `GroupBuilder::with_kernels` gives
//! exactly the bytes of G1's spec oracle (`g1_util::oracle_region`, against
//! which G1's scalar builder is checked) over G1's differential inputs, and
//! exactly the checked-in golden files of slice 034
//! (`tests/golden/gb2/*.txt`), which are read here and never written.
//!
//! Also K1's normative check (acceptance 3, design 03 §9.3): at every level
//! K1 equals `xxhash-rust`'s XXH3-64 at both fixed lengths, over random
//! pages and several seeds. It lives here because `gluon-simd` has no
//! `xxhash-rust` dependency.
//!
//! Seeds: `GLUON_G2_SEEDS` (default 2) or `GLUON_G2_SEED`.

mod g1_util;
mod g2_util;

use std::fmt::Write as _;
use std::path::PathBuf;

use g1_util::*;
use g2_util::*;

/// Builds `m` under `c` at every level and compares each region with the
/// spec oracle.
fn identical_at_every_level(m: &Model, c: &BuilderConfig, id: ObjectIdentity, ctx: &str) {
    let want = oracle_region(m, c, id);
    for k in levels() {
        let got = build_at(m, c, id, k, ctx);
        assert_region_eq(&got, &want, &format!("{ctx}: level {}", k.level()));
    }
}

/// `C` in {0, 1, 512, 1,024, 2,048} and `O` in {0, `C`}.
fn grid() -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for c in [0usize, 1, 512, 1024, 2048] {
        for o in [0, c] {
            if !out.contains(&(c, o)) {
                out.push((c, o));
            }
        }
    }
    out
}

// ───────────────────────────── G1's differential inputs ─────────────────────────────

#[test]
fn bytes_equal_the_oracle_on_random_models_every_cutoff_and_shape() {
    for seed in g2_seeds(2) {
        for shape in SHAPES {
            for (c, o) in grid() {
                let m = random_model(seed, shape, 40, c, o, true);
                let ctx = format!("seed {seed} {shape:?} (C, O) = ({c}, {o})");
                identical_at_every_level(&m, &cfg_co(c, o), ID, &ctx);
            }
        }
    }
}

#[test]
fn bytes_equal_the_oracle_under_random_writer_numbers() {
    for seed in g2_seeds(2) {
        let mut rng = SimRng::new(seed ^ 0x5EED_0005);
        for case in 0..12 {
            let c = [0usize, 1, 64, 512, 1024, 2048][rng.below(6) as usize];
            let o = if rng.chance(1, 2) { 0 } else { c };
            let tie = [0u8, 1, 50, 75, 99, 100][rng.below(6) as usize];
            let s = [0usize, 1, 64, 128, 256, 4096][rng.below(6) as usize];
            let r = [1usize, 2, 3, 5, 64][rng.below(5) as usize];
            let co = cfg(c, o, tie, s, r);
            let shape = SHAPES[rng.below(3) as usize];
            let mut m = random_model(seed * 100 + case, shape, 30, c, o, false);
            let mut seq = 1 << 40;
            for i in 0..rng.below(300) {
                seq += 1;
                let len = rng.below(200) as usize;
                m.put(
                    format!("small/{i:06}").as_bytes(),
                    seq,
                    Kind::Value,
                    &value_bytes(&mut rng, len),
                );
            }
            let ctx = format!("seed {seed} case {case}: {co:?} {shape:?}");
            identical_at_every_level(&m, &co, ID, &ctx);
        }
    }
}

#[test]
fn bytes_equal_the_oracle_on_edge_keys_and_lengths() {
    for (c, o) in grid() {
        identical_at_every_level(
            &edge_model(c, o),
            &cfg_co(c, o),
            ID,
            &format!("edge keys (C, O) = ({c}, {o})"),
        );
        let mut rng = SimRng::new(0x0E1D + c as u64);
        let mut m = Model::default();
        for (i, len) in edge_lengths(c).into_iter().enumerate() {
            let k = format!("len-{i:02}");
            m.put(k.as_bytes(), 50, Kind::Value, &value_bytes(&mut rng, len));
            m.put(k.as_bytes(), 49, Kind::Value, &value_bytes(&mut rng, len));
        }
        identical_at_every_level(
            &m,
            &cfg_co(c, o),
            ID,
            &format!("every edge length (C, O) = ({c}, {o})"),
        );
    }
}

#[test]
fn bytes_equal_the_oracle_on_versions_tie_runs_and_full_pages() {
    for (c, o) in [
        (0usize, 0usize),
        (512, 0),
        (512, 512),
        (1024, 0),
        (2048, 2048),
    ] {
        identical_at_every_level(
            &versions_model(0),
            &cfg_co(c, o),
            ID,
            &format!("300 versions (C, O) = ({c}, {o})"),
        );
    }
    for per in [16u64, 32, 64] {
        for tie in [0u8, 75, 100] {
            identical_at_every_level(
                &entity_model(per, 2048 / per, 100),
                &cfg(0, 0, tie, 128, 2),
                ID,
                &format!("shape 3, {per} per entity, tie {tie}"),
            );
        }
    }
    identical_at_every_level(&long_tie_model(), &cfg_co(0, 0), ID, "long tie run");
    identical_at_every_level(&dense_model(), &cfg_co(0, 0), ID, "dense 256");
}

#[test]
fn bytes_equal_the_oracle_on_run_edges_and_large_values() {
    for (name, m) in run_edge_models() {
        for c in [0usize, 512] {
            identical_at_every_level(&m, &cfg_co(c, 0), ID, &format!("{name} C = {c}"));
        }
    }
    let mut rng = SimRng::new(0x1A26E);
    let mut m = Model::default();
    for (i, &len) in [65_537usize, 70_000, 131_072, 131_073, 200_000, 65_536]
        .iter()
        .enumerate()
    {
        m.put(
            format!("big-{i}").as_bytes(),
            5 + i as u64,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
        m.put(
            format!("big-{i}").as_bytes(),
            1 + i as u64,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
    }
    for (c, o) in [(0usize, 0usize), (512, 512), (2048, 0)] {
        identical_at_every_level(
            &m,
            &cfg_co(c, o),
            ID,
            &format!("large values (C, O) = ({c}, {o})"),
        );
    }
}

#[test]
fn bytes_equal_the_oracle_under_other_object_identities() {
    // The object seed reaches every key page's checksum (K1 at 4,088
    // bytes) and only those; rhash (K1 at 4,096) uses SEED_FILE.
    let m = random_model(7, Shape::Random16, 200, 0, 0, true);
    for id in [
        ObjectIdentity {
            store_uuid: [0; 16],
            origin_shard: 0,
            object_id: 0,
            nonce: 0,
        },
        ObjectIdentity {
            store_uuid: [0xFF; 16],
            origin_shard: u32::MAX,
            object_id: u64::MAX,
            nonce: u64::MAX,
        },
        ObjectIdentity { object_id: 1, ..ID },
    ] {
        identical_at_every_level(&m, &cfg_co(0, 0), id, &format!("identity {id:?}"));
    }
}

#[test]
fn new_builds_the_same_bytes_as_with_kernels() {
    // `GroupBuilder::new` (the process-wide kernels) and every forced level
    // agree with each other, not only with the oracle.
    let m = random_model(3, Shape::TenantEntityId, 300, 512, 0, true);
    let c = cfg_co(512, 0);
    let base = build(&m, &c, "new");
    for k in levels() {
        let r = build_at(&m, &c, ID, k, "with_kernels");
        assert_eq!(r.pages, base.pages, "level {}: pages", k.level());
        assert_eq!(r.refs, base.refs, "level {}: refs", k.level());
    }
}

// ───────────────────────────── golden files at every level ─────────────────────────────

// The inputs of `g1_golden.rs` (slice 034), copied: that file is frozen and
// its generators are private. Each golden file records an XXH3-64 of its
// input stream, so a drifted copy fails on the `input` line, not silently.

const GOLDEN_ID: ObjectIdentity = ObjectIdentity {
    store_uuid: *b"golden-gb2-uuid!",
    origin_shard: 3,
    object_id: 0x0000_0000_06B2_0001,
    nonce: 0x0123_4567_89AB_CDEF,
};

struct Mix(u64);

impl Mix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(len + 8);
        while v.len() < len {
            v.extend_from_slice(&self.next().to_le_bytes());
        }
        v.truncate(len);
        v
    }
}

fn keyonly_input() -> Model {
    let mut g = Mix(0x6B2_0001);
    let mut m = Model::default();
    let mut seq = 1_000_000;
    let mut entries = 0;
    let mut k = 0u32;
    while entries < 1000 {
        let fill = 30 + g.below(870) as usize;
        let mut key = format!("gk/{k:06}/").into_bytes();
        key.extend((0..fill).map(|i| b'a' + ((i as u64 + g.below(3)) % 26) as u8));
        k += 1;
        let versions = if g.below(5) == 0 { 2 } else { 1 };
        for _ in 0..versions.min(1000 - entries) {
            seq += 1;
            if g.below(10) == 0 {
                m.put(&key, seq, Kind::Tombstone, &[]);
            } else {
                let len = g.below(101) as usize;
                m.put(&key, seq, Kind::Value, &g.bytes(len));
            }
            entries += 1;
        }
    }
    m
}

fn mixed_input() -> Model {
    let mut g = Mix(0x6B2_0002);
    let mut m = Model::default();
    let lens = [
        0usize, 1, 511, 512, 513, 1023, 1024, 1025, 2047, 2048, 2049, 3000, 4095, 4096, 4097, 6000,
        65_535, 65_536, 65_537, 100_000,
    ];
    let mut seq = 5_000;
    for (i, &len) in lens.iter().enumerate() {
        for rep in 0..3u32 {
            let key = format!("mixed/{i:02}/{rep}");
            let versions = 1 + (i as u32 + rep) % 3;
            for v in 0..versions {
                seq += 1;
                let l = if v == 0 {
                    len
                } else {
                    lens[g.below(lens.len() as u64) as usize]
                };
                if (i as u32 + rep + v) % 7 == 3 {
                    m.put(key.as_bytes(), seq, Kind::Tombstone, &[]);
                } else {
                    m.put(key.as_bytes(), seq, Kind::Value, &g.bytes(l));
                }
            }
        }
    }
    for j in 0..60u32 {
        seq += 1;
        let len = g.below(10_000) as usize;
        m.put(
            format!("mixed/zz/{j:04}").as_bytes(),
            seq,
            Kind::Value,
            &g.bytes(len),
        );
    }
    m
}

fn close_input() -> Model {
    let mut g = Mix(0x6B2_0003);
    let mut m = Model::default();
    let mut seq = 1;
    for e in 0..60u64 {
        for j in 0..16u64 {
            seq += 1;
            let k = format!("tenant{:03}:entity{e:05}:{:08}", e / 20, 3 * j);
            m.put(k.as_bytes(), seq, Kind::Value, &g.bytes(100));
        }
    }
    m
}

fn versions_input() -> Model {
    let mut g = Mix(0x6B2_0004);
    let mut m = Model::default();
    for k in [b"ver/a".as_slice(), b"ver/b", b"ver/z"] {
        for v in 0..3u64 {
            let len = g.below(1001) as usize;
            m.put(k, 10 + v, Kind::Value, &g.bytes(len));
        }
    }
    for v in 0..300u64 {
        if v % 31 == 7 {
            m.put(b"ver/hot", 1_000 + v, Kind::Tombstone, &[]);
        } else {
            let len = g.below(1001) as usize;
            m.put(b"ver/hot", 1_000 + v, Kind::Value, &g.bytes(len));
        }
    }
    m
}

fn cap_input() -> Model {
    let mut g = Mix(0x6B2_0005);
    let mut m = Model::default();
    for i in 0..5u64 {
        m.put(
            format!("cap/{i}").as_bytes(),
            1 + i,
            Kind::Value,
            &g.bytes(65_536),
        );
    }
    m
}

const HUGE_LEN: usize = 33 * 1024 * 1024 + 1;

fn large_input() -> Model {
    let mut g = Mix(0x6B2_0006);
    let mut m = Model::default();
    m.put(b"large/a", 11, Kind::Value, &g.bytes(10));
    m.put(b"large/b", 12, Kind::Value, &g.bytes(65_537));
    m.put(b"large/c", 13, Kind::Value, &g.bytes(HUGE_LEN));
    m.put(b"large/d", 14, Kind::Value, &g.bytes(100));
    m
}

fn input_hash(m: &Model) -> u64 {
    let mut b = Vec::new();
    for e in m.entries() {
        b.extend_from_slice(&(e.key.len() as u32).to_le_bytes());
        b.extend_from_slice(&e.key);
        b.extend_from_slice(&e.seq.to_le_bytes());
        b.push(e.kind as u8);
        b.extend_from_slice(&(e.value.len() as u32).to_le_bytes());
        b.extend_from_slice(&e.value);
    }
    xxh3(&b, 0)
}

/// The golden file's text for a region, in `g1_golden.rs`'s format.
fn golden_text(name: &str, m: &Model, c: &BuilderConfig, r: &GroupRegion) -> String {
    let mut s = String::new();
    let id = GOLDEN_ID;
    writeln!(
        s,
        "# gluon GB2 golden file, page level (slice 034). GLUON_BLESS=1 rewrites it;"
    )
    .unwrap();
    writeln!(
        s,
        "# only an maintainer commit that names the format change may change it."
    )
    .unwrap();
    writeln!(s, "case {name}").unwrap();
    writeln!(
        s,
        "writer C={} O={} tie_min_fill={} S={} R={}",
        c.inline_max, c.old_inline_max, c.tie_min_fill, c.small_value_max, c.run_cap_pages
    )
    .unwrap();
    let uuid: String = id.store_uuid.iter().map(|b| format!("{b:02x}")).collect();
    writeln!(
        s,
        "object store_uuid={uuid} origin_shard={} object_id={:#018x} nonce={:#018x}",
        id.origin_shard, id.object_id, id.nonce
    )
    .unwrap();
    writeln!(s, "input entries={} xxh3={:016x}", m.len(), input_hash(m)).unwrap();
    writeln!(
        s,
        "pages key={} group={} large={}",
        r.key_pages, r.group_pages, r.large_pages
    )
    .unwrap();
    for (p, page) in r.pages.iter().enumerate() {
        writeln!(s, "{p:05} {:016x}", xxh3(page, 0)).unwrap();
    }
    s
}

fn golden_at_every_level(name: &str, m: &Model, c: BuilderConfig) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/gb2")
        .join(format!("{name}.txt"));
    let have = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("{name}: golden file {} ({e})", path.display()));
    let input_line = format!("input entries={} xxh3={:016x}", m.len(), input_hash(m));
    assert!(
        have.lines().any(|l| l == input_line),
        "{name}: test bug: the copied input generator drifted from g1_golden.rs ({input_line})"
    );
    for k in levels() {
        let r = build_at(m, &c, GOLDEN_ID, k, name);
        let text = golden_text(name, m, &c, &r);
        if have != text {
            let first = have
                .lines()
                .zip(text.lines())
                .position(|(a, b)| a != b)
                .unwrap_or(have.lines().count().min(text.lines().count()));
            panic!(
                "{name}: level {}: bytes differ from the golden file at line {}:\n  file:  {:?}\n  built: {:?}",
                k.level(),
                first + 1,
                have.lines().nth(first),
                text.lines().nth(first)
            );
        }
    }
}

#[test]
fn golden_files_at_every_level() {
    let keyonly = keyonly_input();
    let mixed = mixed_input();
    let close = close_input();
    let versions = versions_input();
    golden_at_every_level("g-keyonly", &keyonly, cfg(0, 0, 75, 128, 2));
    golden_at_every_level("g-inline", &keyonly, cfg(1024, 0, 75, 128, 2));
    golden_at_every_level("g-mixed", &mixed, cfg(1024, 0, 75, 128, 2));
    golden_at_every_level("g-cutoff-c0", &mixed, cfg(0, 0, 75, 128, 2));
    golden_at_every_level("g-cutoff-c2048", &mixed, cfg(2048, 0, 75, 128, 2));
    golden_at_every_level("g-close-tie0", &close, cfg(0, 0, 0, 128, 2));
    golden_at_every_level("g-close-tie75", &close, cfg(0, 0, 75, 128, 2));
    golden_at_every_level("g-close-s128-r2", &close, cfg(0, 0, 75, 128, 2));
    golden_at_every_level("g-close-s128-r5", &close, cfg(0, 0, 75, 128, 5));
    golden_at_every_level("g-versions-o0", &versions, cfg(512, 0, 75, 128, 2));
    golden_at_every_level("g-versions-oc", &versions, cfg(512, 512, 75, 128, 2));
    golden_at_every_level("g-cap", &cap_input(), cfg(0, 0, 75, 128, 2));
    golden_at_every_level("g-default", &mixed, BuilderConfig::default());
}

#[test]
fn golden_g_large_at_every_level() {
    golden_at_every_level("g-large", &large_input(), cfg(0, 0, 75, 128, 2));
}

// ───────────────────────────── K1 against xxhash-rust ─────────────────────────────

/// K1 at both lengths equals `xxhash_rust::xxh3::xxh3_64_with_seed` at
/// every level, over random pages, page-shaped pages and several seeds.
#[test]
fn k1_equals_xxhash_rust_at_both_lengths() {
    for seed in g2_seeds(4) {
        let mut rng = SimRng::new(seed ^ 0x6201);
        let mut pages: Vec<PageBuf> = Vec::new();
        for _ in 0..16 {
            let mut p = [0u8; PAGE_SIZE];
            p.copy_from_slice(&random_bytes(&mut rng, PAGE_SIZE));
            pages.push(p);
        }
        pages.push([0u8; PAGE_SIZE]);
        pages.push([0xFF; PAGE_SIZE]);
        // Real key pages and run pages.
        let m = random_model(seed, Shape::Random16, 60, 0, 0, false);
        let r = build(&m, &cfg_co(0, 0), "k1 pages");
        pages.extend(r.pages.iter().take(8));
        let hseeds = [0u64, SEED_FILE, seed_of(&ID), u64::MAX, rng.next_u64()];
        for (pi, p) in pages.iter().enumerate() {
            let p88: &[u8; 4088] = p[..4088].try_into().unwrap();
            for &hs in &hseeds {
                let w88 = xxh3(&p[..4088], hs);
                let w96 = xxh3(p, hs);
                for k in levels() {
                    let got88 = no_panic(|| k.xxh3_4088(p88, hs)).unwrap_or_else(|e| {
                        panic!("seed {seed} page {pi}: level {}: {e}", k.level())
                    });
                    assert_eq!(
                        got88,
                        w88,
                        "seed {seed} page {pi} hash seed {hs:#x}: K1 4,088 at {}",
                        k.level()
                    );
                    let got96 = no_panic(|| k.xxh3_4096(p, hs)).unwrap_or_else(|e| {
                        panic!("seed {seed} page {pi}: level {}: {e}", k.level())
                    });
                    assert_eq!(
                        got96,
                        w96,
                        "seed {seed} page {pi} hash seed {hs:#x}: K1 4,096 at {}",
                        k.level()
                    );
                }
            }
        }
    }
}

#[test]
fn k1_reproduces_built_checksums_and_rhash() {
    // On G1's own pages: the trailer checksum is K1 at 4,088 bytes under
    // the object seed, and rhash[j] is K1 at 4,096 bytes under SEED_FILE.
    let m = random_model(11, Shape::TenantEntityId, 200, 0, 0, false);
    let r = build(&m, &cfg_co(0, 0), "k1 built");
    let seed = seed_of(&ID);
    for p in key_page_numbers(&r.pages, r.group_pages) {
        let page = &r.pages[p as usize];
        let h = hdr(page);
        let p88: &[u8; 4088] = page[..4088].try_into().unwrap();
        for k in levels() {
            let got = no_panic(|| k.xxh3_4088(p88, seed))
                .unwrap_or_else(|e| panic!("key page {p}: level {}: {e}", k.level()));
            assert_eq!(
                got,
                le64(page, 0xFF8),
                "key page {p}: checksum at {}",
                k.level()
            );
            for j in 0..h.run_pages {
                let rp = &r.pages[p as usize + 1 + j];
                assert_eq!(
                    k.xxh3_4096(rp, SEED_FILE),
                    rhash(page, &h, j),
                    "group {p} run page {j}: rhash at {}",
                    k.level()
                );
            }
        }
    }
}
