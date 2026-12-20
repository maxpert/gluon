//! Slice 034 (G1), acceptance 6: golden files at page level (design 04
//! §1.9 "Golden files").
//!
//! Each case has a fixed input (from a local splitmix64 generator, so the
//! input does not depend on any engine code), a fixed object identity and
//! all five writer numbers. Its file in `tests/golden/gb2/<case>.txt` holds
//! the writer numbers, the identity, the page counts, an XXH3-64 of the
//! input stream, and one line per page of the group and large regions:
//! `<logical page> <XXH3-64 of the 4,096 bytes, seed 0, 16 hex digits>`.
//! (Table files arrive in G3.) Each case also reads back through the walk
//! and equals its input, and its bytes equal the spec oracle's.
//!
//! **Blessing.** The expected files do not exist at the red commit. The
//! implementer writes them once the slice is green, with
//!
//! ```sh
//! GLUON_BLESS=1 scripts/heavy cargo test -p gluon-storage --release --test g1_golden
//! ```
//!
//! and commits them. After that, a golden file changes only in an
//! maintainer commit that names the format change.
//!
//! The cases (§1.9, and the slice's G-default). Unless a case says
//! otherwise its numbers are `C` = 0, `O` = 0, `tie_min_fill` = 75, `S` =
//! 128, `R` = 2 (§1.9):
//!
//! | File | Content | `(C, O, tie, S, R)` |
//! |---|---|---|
//! | `g-keyonly` | 1,000 entries, values 0–100 B, tombstones, long keys (many key pages) | (0, 0, 75, 128, 2) |
//! | `g-inline` | the G-keyonly input | (1,024, 0, 75, 128, 2) |
//! | `g-mixed` | values across every class boundary, tombstones, values that straddle run pages, old versions | (1,024, 0, 75, 128, 2) |
//! | `g-cutoff-c0`, `g-cutoff-c2048` | the G-mixed input | (0, 0, ...), (2,048, 0, ...) |
//! | `g-close-tie0`, `g-close-tie75`, `g-close-s128-r2`, `g-close-s128-r5` | shape 3 at 16 keys per entity, 100 B values | (0, 0, 0, 128, 2), (0, 0, 75, 128, 2), (0, 0, 75, 128, 2), (0, 0, 75, 128, 5) |
//! | `g-versions-o0`, `g-versions-oc` | 300 versions of one key and 3 of others, values 0–1,000 B | (512, 0, ...), (512, 512, ...) |
//! | `g-cap` | 4 × 65,536 B (one group of exactly 64 run pages), then one more 65,536 B value | (0, 0, 75, 128, 2) |
//! | `g-default` | the G-mixed input at the defaults | (512, 0, 75, 128, 2) |
//! | `g-large` | values of 65,537 B and of 33 MiB + 1 (529 segments, two directory pages), between two small run values | (0, 0, 75, 128, 2) |
//!
//! Two spec gaps, recorded in the slice report: G-close's `(S, R)` = (128,
//! 2) case has the same five numbers as its `tie_min_fill` = 75 case under
//! §1.9's defaults (kept as two files, as listed); and G-versions' "`O` =
//! `C`" is the same as `O` = 0 at the default `C` = 0, so it uses `C` = 512
//! (the store default of the decision "Inline cutoff default 512 B").

mod g1_util;

use std::fmt::Write as _;
use std::path::PathBuf;

use g1_util::*;

/// The golden object identity.
const GOLDEN_ID: ObjectIdentity = ObjectIdentity {
    store_uuid: *b"golden-gb2-uuid!",
    origin_shard: 3,
    object_id: 0x0000_0000_06B2_0001,
    nonce: 0x0123_4567_89AB_CDEF,
};

/// splitmix64: the golden inputs' only source of randomness.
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

/// G-keyonly's input: 1,000 entries over 800 keys of 40 to 900 bytes, values
/// of 0 to 100 bytes, 10% tombstones.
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

/// G-mixed's input: every class boundary at `C` in {0, 512, 1,024, 2,048},
/// tombstones, values that straddle run pages, and old versions.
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

/// G-close's input: shape 3 at 16 keys per entity, 100 B values.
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

/// G-versions' input: 300 versions of one key and 3 of others.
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

/// G-cap's input.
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

/// 33 MiB + 1: 529 segments of 64 KiB, so two directory pages of 509
/// entries.
const HUGE_LEN: usize = 33 * 1024 * 1024 + 1;

/// G-large's input (§1.9): a value of 65,537 bytes and one of 33 MiB + 1,
/// between two small values.
fn large_input() -> Model {
    let mut g = Mix(0x6B2_0006);
    let mut m = Model::default();
    m.put(b"large/a", 11, Kind::Value, &g.bytes(10));
    m.put(b"large/b", 12, Kind::Value, &g.bytes(65_537));
    m.put(b"large/c", 13, Kind::Value, &g.bytes(HUGE_LEN));
    m.put(b"large/d", 14, Kind::Value, &g.bytes(100));
    m
}

/// Slice 060: G-seq0's input. 700 unique keys of 18 to 57 bytes, every seq
/// 0 (a bottom table written with no snapshot held), values of 1 to 300
/// bytes (runs at `C` = 0), every ninth value empty (inline, no heap
/// bytes), and two values of more than 65,536 bytes (large: the page that
/// holds their references keeps its `vend` column).
fn seq0_input() -> Model {
    let mut g = Mix(0x6B2_0060);
    let mut m = Model::default();
    for k in 0..700u32 {
        let fill = 8 + g.below(40) as usize;
        let mut key = format!("z0/{k:06}/").into_bytes();
        key.extend((0..fill).map(|i| b'a' + ((i as u64 + g.below(5)) % 26) as u8));
        let len = match k {
            350 | 351 => 65_537 + g.below(5_000) as usize,
            _ if k % 9 == 0 => 0,
            _ => 1 + g.below(300) as usize,
        };
        let v = g.bytes(len);
        m.put(&key, 0, Kind::Value, &v);
    }
    m
}

/// Slice 060: G-seq0-held's input. 320 keys under a held snapshot: about
/// a third hold 1 to 3 versions kept above the snapshot, with seqs above
/// 2^32 (pages holding them have `seq_w` 8), a tenth of those tombstones;
/// then each key's newest version at or below the snapshot, zeroed (seq
/// 0); every eleventh key was created after the snapshot (held versions
/// only, nothing zeroed). Values of 0 to 200 bytes.
fn seq0_held_input() -> Model {
    let mut g = Mix(0x6B2_0061);
    let mut m = Model::default();
    let mut seq: u64 = (1 << 32) + 7;
    for k in 0..320u32 {
        let pad = g.below(30) as usize;
        let key = format!("zh/{k:05}/{}", "x".repeat(pad)).into_bytes();
        let fresh = k % 11 == 5;
        if fresh || g.below(3) == 0 {
            for _ in 0..1 + g.below(3) {
                seq += 1 + g.below(1_000);
                if g.below(10) == 0 {
                    m.put(&key, seq, Kind::Tombstone, &[]);
                } else {
                    let len = g.below(201) as usize;
                    let v = g.bytes(len);
                    m.put(&key, seq, Kind::Value, &v);
                }
            }
        }
        if !fresh {
            let len = if k % 7 == 0 {
                0
            } else {
                1 + g.below(200) as usize
            };
            let v = g.bytes(len);
            m.put(&key, 0, Kind::Value, &v);
        }
    }
    m
}

/// XXH3-64 (seed 0) of the input stream: per entry, key length, key, seq,
/// kind, value length, value, all little-endian.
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
        "writer C={} O={} tie_min_fill={} S={} R={}{}",
        c.inline_max,
        c.old_inline_max,
        c.tie_min_fill,
        c.small_value_max,
        c.run_cap_pages,
        // Slice 060: only the lean cases name the option, so the files of
        // the cases written before it do not change.
        if c.lean_pages { " lean_pages=true" } else { "" }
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

fn golden_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/gb2")
        .join(format!("{name}.txt"))
}

fn golden(name: &str, m: &Model, c: BuilderConfig) {
    let r = build_with(m, &c, GOLDEN_ID, name);
    assert_region_eq(&r, &oracle_region(m, &c, GOLDEN_ID), name);
    let back = read_scan(&r.pages, meta_of(&r, &c, GOLDEN_ID))
        .unwrap_or_else(|e| panic!("{name}: scan: {e}"));
    let want = m.entries();
    assert_eq!(back.len(), want.len(), "{name}: entries");
    for (i, (g, e)) in back.iter().zip(&want).enumerate() {
        assert!(
            g.key == e.key && own(g) == (e.seq, e.kind, e.value.clone()),
            "{name}: entry {i} does not read back"
        );
    }
    let text = golden_text(name, m, &c, &r);
    let path = golden_path(name);
    if std::env::var("GLUON_BLESS").ok().as_deref() == Some("1") {
        std::fs::create_dir_all(path.parent().unwrap()).expect("golden dir");
        std::fs::write(&path, &text).unwrap_or_else(|e| panic!("{name}: bless: {e}"));
        return;
    }
    let have = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "{name}: golden file {} is missing ({e}). The implementer blesses it once \
             the slice is green: GLUON_BLESS=1 cargo test --test g1_golden",
            path.display()
        )
    });
    if have != text {
        let first = have
            .lines()
            .zip(text.lines())
            .position(|(a, b)| a != b)
            .unwrap_or(have.lines().count().min(text.lines().count()));
        panic!(
            "{name}: bytes differ from the golden file {} at line {}:\n  file:  {:?}\n  built: {:?}",
            path.display(),
            first + 1,
            have.lines().nth(first),
            text.lines().nth(first)
        );
    }
}

#[test]
fn golden_g_keyonly() {
    golden("g-keyonly", &keyonly_input(), cfg(0, 0, 75, 128, 2));
}

#[test]
fn golden_g_inline() {
    golden("g-inline", &keyonly_input(), cfg(1024, 0, 75, 128, 2));
}

#[test]
fn golden_g_mixed() {
    golden("g-mixed", &mixed_input(), cfg(1024, 0, 75, 128, 2));
}

#[test]
fn golden_g_cutoff() {
    golden("g-cutoff-c0", &mixed_input(), cfg(0, 0, 75, 128, 2));
    golden("g-cutoff-c2048", &mixed_input(), cfg(2048, 0, 75, 128, 2));
}

#[test]
fn golden_g_close() {
    let m = close_input();
    golden("g-close-tie0", &m, cfg(0, 0, 0, 128, 2));
    golden("g-close-tie75", &m, cfg(0, 0, 75, 128, 2));
    golden("g-close-s128-r2", &m, cfg(0, 0, 75, 128, 2));
    golden("g-close-s128-r5", &m, cfg(0, 0, 75, 128, 5));
}

#[test]
fn golden_g_versions() {
    let m = versions_input();
    golden("g-versions-o0", &m, cfg(512, 0, 75, 128, 2));
    golden("g-versions-oc", &m, cfg(512, 512, 75, 128, 2));
}

#[test]
fn golden_g_cap() {
    let m = cap_input();
    golden("g-cap", &m, cfg(0, 0, 75, 128, 2));
}

#[test]
fn golden_g_default() {
    golden("g-default", &mixed_input(), BuilderConfig::default());
}

#[test]
fn golden_g_large() {
    golden("g-large", &large_input(), cfg(0, 0, 75, 128, 2));
}

#[test]
fn golden_inputs_exercise_their_cases() {
    // Test-bug guards, from the oracle alone: the inputs reach what each
    // case is for.
    let ko = oracle_region(&keyonly_input(), &cfg(0, 0, 75, 128, 2), GOLDEN_ID);
    assert!(ko.key_pages >= 40, "g-keyonly: {} key pages", ko.key_pages);
    let ki = oracle_region(&keyonly_input(), &cfg(1024, 0, 75, 128, 2), GOLDEN_ID);
    // At C = 1,024 the newest versions are inline; old versions (O = 0)
    // still go to runs.
    assert!(
        ki.group_pages - ki.key_pages < ko.group_pages - ko.key_pages,
        "g-inline: fewer run pages than g-keyonly"
    );
    let cap = oracle_region(&cap_input(), &cfg(0, 0, 75, 128, 2), GOLDEN_ID);
    assert_eq!(hdr(&cap.pages[0]).run_pages, 64, "g-cap: 64 run pages");
    let mixed = oracle_region(&mixed_input(), &cfg(1024, 0, 75, 128, 2), GOLDEN_ID);
    assert!(mixed.large_pages > 0, "g-mixed: a large region");
    let t0 = oracle_region(&close_input(), &cfg(0, 0, 0, 128, 2), GOLDEN_ID);
    let t75 = oracle_region(&close_input(), &cfg(0, 0, 75, 128, 2), GOLDEN_ID);
    let r5 = oracle_region(&close_input(), &cfg(0, 0, 75, 128, 5), GOLDEN_ID);
    assert_ne!(t0.sizes(), t75.sizes(), "g-close: tie 0 and 75 differ");
    assert_ne!(t75.sizes(), r5.sizes(), "g-close: R = 2 and 5 differ");
    let v0 = oracle_region(&versions_input(), &cfg(512, 0, 75, 128, 2), GOLDEN_ID);
    let vc = oracle_region(&versions_input(), &cfg(512, 512, 75, 128, 2), GOLDEN_ID);
    assert_ne!(v0.pages, vc.pages, "g-versions: O = 0 and O = C differ");
    // g-large: b's extent is 1 directory page and 17 segment pages; c's is
    // 2 directory pages (page_type 5) and 8,449 segment pages.
    let lg = oracle_region(&large_input(), &cfg(0, 0, 75, 128, 2), GOLDEN_ID);
    assert_eq!(HUGE_LEN.div_ceil(SEGMENT_SIZE), 529, "g-large: segments");
    assert_eq!(lg.large_pages, 18 + 2 + 8449, "g-large: large pages");
    let dirs: Vec<u32> = (0..lg.large_pages)
        .filter(|&i| {
            let pg = &lg.pages[(lg.group_pages + i) as usize];
            pg[0xFF4] == PAGE_TYPE_LARGE_DIR
                && le32(pg, 0xFF0) == lg.group_pages + i
                && le64(pg, 0xFE8) == GOLDEN_ID.object_id
        })
        .collect();
    assert_eq!(dirs, vec![0, 18, 19], "g-large: directory pages");
}

// ───────────────────────────── slice 060 ─────────────────────────────

/// Slice 060 §4.4/§5: `g-seq0`, every seq 0 at `C` = 0, built with
/// `lean_pages` (so `NO_VEND` on every key page with an empty value heap).
/// The file does not exist at the red commit; the implementer blesses it
/// in the commit "slice 060: goldens for the NO_VEND format change" (R7).
#[test]
fn golden_g_seq0() {
    golden("g-seq0", &seq0_input(), lean(cfg(0, 0, 75, 128, 2)));
}

/// Slice 060: `g-seq0-held`, zeroed and held entries mixed (held seqs
/// above 2^32), `C` = 0, `lean_pages`.
#[test]
fn golden_g_seq0_held() {
    golden(
        "g-seq0-held",
        &seq0_held_input(),
        lean(cfg(0, 0, 75, 128, 2)),
    );
}

/// Slice 060: the lean golden inputs reach what their cases are for (from
/// the spec oracle alone).
#[test]
fn golden_seq0_inputs_exercise_their_cases() {
    let c = lean(cfg(0, 0, 75, 128, 2));
    let z = oracle_region(&seq0_input(), &c, GOLDEN_ID);
    let keys = key_page_numbers(&z.pages, z.group_pages);
    let hs: Vec<Hdr> = keys.iter().map(|&p| hdr(&z.pages[p as usize])).collect();
    assert!(keys.len() >= 4, "g-seq0: {} key pages", keys.len());
    assert!(
        hs.iter()
            .all(|h| h.seq_w == 0 && h.seq_base == 0 && h.seq_max == 0)
    );
    assert!(hs.iter().any(|h| h.n > 1), "g-seq0: n > 1 at seq_w 0");
    assert!(
        hs.iter().filter(|h| h.flags & NO_VEND != 0).count() >= keys.len() - 1,
        "g-seq0: NO_VEND on the pages without a large reference"
    );
    assert!(
        hs.iter()
            .any(|h| h.flags & NO_VEND == 0 && h.flags & HAS_LARGE != 0),
        "g-seq0: the page with large references keeps vend"
    );
    let h = oracle_region(&seq0_held_input(), &c, GOLDEN_ID);
    let keys = key_page_numbers(&h.pages, h.group_pages);
    let hs: Vec<Hdr> = keys.iter().map(|&p| hdr(&h.pages[p as usize])).collect();
    assert!(
        hs.iter().any(|h| h.seq_w == 8 && h.seq_base == 0),
        "g-seq0-held: a page mixing zeroed and held seqs above 2^32"
    );
    assert!(
        h.entries.iter().any(|e| e.seq == 0) && h.entries.iter().any(|e| e.seq > 1 << 32),
        "g-seq0-held: zeroed and held entries"
    );
    assert!(
        h.entries.iter().any(|e| e.seq == 0 && e.same_key),
        "g-seq0-held: a zeroed entry under a held version of its key"
    );
    // The two encodings differ only where `NO_VEND` applies: the lean
    // oracle with the option off is the pre-slice layout.
    let off = oracle_region(&seq0_input(), &cfg(0, 0, 75, 128, 2), GOLDEN_ID);
    assert_ne!(off.pages, z.pages, "g-seq0: lean changes the bytes");
}
