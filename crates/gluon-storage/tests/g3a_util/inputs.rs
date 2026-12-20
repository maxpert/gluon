//! The golden inputs of design 04 §1.9, as slice 034 fixed them in
//! `tests/g1_golden.rs` (private there, so copied here verbatim). The copy
//! cannot drift: [`g1_input_line`] reads each case's `input entries=N
//! xxh3=H` line from the checked-in G1 golden file, and `g3a_golden`
//! asserts the copy hashes to it.
//!
//! Plus G-keyonly-forged (slice 038): the G-keyonly input and one more
//! entry whose value holds a complete key page image, correctly checksummed
//! under the golden identity for the logical page that the value's bytes
//! land on (design 04 §1.9's last hostile case, as a whole table).

use std::path::PathBuf;

use super::*;

/// The golden object identity (G1's).
pub const GOLDEN_ID: ObjectIdentity = ObjectIdentity {
    store_uuid: *b"golden-gb2-uuid!",
    origin_shard: 3,
    object_id: 0x0000_0000_06B2_0001,
    nonce: 0x0123_4567_89AB_CDEF,
};

/// splitmix64: the golden inputs' only source of randomness.
pub struct Mix(pub u64);

impl Mix {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    pub fn bytes(&mut self, len: usize) -> Vec<u8> {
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
pub fn keyonly_input() -> Model {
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
pub fn mixed_input() -> Model {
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
pub fn close_input() -> Model {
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
pub fn versions_input() -> Model {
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
pub fn cap_input() -> Model {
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
pub const HUGE_LEN: usize = 33 * 1024 * 1024 + 1;

/// G-large's input (§1.9): a value of 65,537 bytes and one of 33 MiB + 1,
/// between two small values.
pub fn large_input() -> Model {
    let mut g = Mix(0x6B2_0006);
    let mut m = Model::default();
    m.put(b"large/a", 11, Kind::Value, &g.bytes(10));
    m.put(b"large/b", 12, Kind::Value, &g.bytes(65_537));
    m.put(b"large/c", 13, Kind::Value, &g.bytes(HUGE_LEN));
    m.put(b"large/d", 14, Kind::Value, &g.bytes(100));
    m
}

/// Slice 060: G-seq0's input (G1's `g1_golden.rs` copy, verbatim). 700 unique keys of 18 to 57 bytes, every seq
/// 0 (a bottom table written with no snapshot held), values of 1 to 300
/// bytes (runs at `C` = 0), every ninth value empty (inline, no heap
/// bytes), and two values of more than 65,536 bytes (large: the page that
/// holds their references keeps its `vend` column).
pub fn seq0_input() -> Model {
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

/// Slice 060: G-seq0-held's input (G1's copy, verbatim). 320 keys under a held snapshot: about
/// a third hold 1 to 3 versions kept above the snapshot, with seqs above
/// 2^32 (pages holding them have `seq_w` 8), a tenth of those tombstones;
/// then each key's newest version at or below the snapshot, zeroed (seq
/// 0); every eleventh key was created after the snapshot (held versions
/// only, nothing zeroed). Values of 0 to 200 bytes.
pub fn seq0_held_input() -> Model {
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
/// kind, value length, value, all little-endian (G1's `input_hash`).
pub fn input_hash(m: &Model) -> u64 {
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

/// `tests/golden/gb2/<name>.txt`, G1's checked-in page-level golden file.
pub fn g1_golden_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden/gb2")
        .join(format!("{name}.txt"))
}

/// The `input entries=N xxh3=H` line of G1's golden file `name`.
pub fn g1_input_line(name: &str) -> String {
    let text = std::fs::read_to_string(g1_golden_path(name))
        .unwrap_or_else(|e| panic!("G1 golden file {name}: {e}"));
    text.lines()
        .find(|l| l.starts_with("input "))
        .unwrap_or_else(|| panic!("G1 golden file {name}: no input line"))
        .to_string()
}

/// The page hashes of G1's golden file `name`: `(logical page, XXH3-64
/// seed 0)` of every group and large region page.
pub fn g1_page_hashes(name: &str) -> Vec<(u32, u64)> {
    let text = std::fs::read_to_string(g1_golden_path(name))
        .unwrap_or_else(|e| panic!("G1 golden file {name}: {e}"));
    text.lines()
        .filter(|l| !l.starts_with('#') && l.as_bytes().first().is_some_and(u8::is_ascii_digit))
        .map(|l| {
            let (p, h) = l.split_once(' ').expect("page line");
            (
                p.parse().expect("page number"),
                u64::from_str_radix(h, 16).expect("page hash"),
            )
        })
        .collect()
}

/// The key of G-keyonly-forged's extra entry: among the G-keyonly keys
/// (next to key 400), so groups follow its group.
pub const FORGED_KEY: &[u8] = b"gk/000400/forged";
/// Its value's length: three pages, so some whole run page lies inside it
/// wherever the run puts it.
pub const FORGED_LEN: usize = 3 * PAGE_SIZE;

/// Where G-keyonly-forged's value lands: `(key page p, run page j, offset
/// of run page j inside the value)`; the forged image is logical page `p +
/// 1 + j`. From G1's oracle, which places entries by length only.
pub fn forged_place(m: &Model, c: &BuilderConfig) -> (u32, u32, usize) {
    let r = oracle_region(m, c, GOLDEN_ID);
    let i = r
        .entries
        .iter()
        .position(|e| e.key == FORGED_KEY)
        .expect("the forged entry");
    let k = r
        .partition
        .iter()
        .position(|p| p.contains(&i))
        .expect("its key page");
    let part = r.partition[k].clone();
    let start: usize = r.entries[part.start..i].iter().map(|e| e.run_len()).sum();
    let j = start.div_ceil(PAGE_SIZE);
    let off = j * PAGE_SIZE - start;
    assert!(
        off + PAGE_SIZE <= FORGED_LEN,
        "test bug: forged page not inside the value"
    );
    (r.refs[k].page, j as u32, off)
}

/// G-keyonly-forged's input at `c` (`C` = 0): the G-keyonly input, then
/// [`FORGED_KEY`] with a value whose whole run page is key page 0's image
/// restamped for its own logical page and sealed with the golden seed.
pub fn forged_input(c: &BuilderConfig) -> Model {
    let mut m = keyonly_input();
    m.put(FORGED_KEY, 2_000_000, Kind::Value, &vec![0u8; FORGED_LEN]);
    let (p, j, off) = forged_place(&m, c);
    let base = oracle_region(&keyonly_input(), c, GOLDEN_ID);
    let mut image = base.pages[0];
    put32(&mut image, 0xFF0, p + 1 + j);
    reseal(&mut image, seed_of(&GOLDEN_ID));
    let mut g = Mix(0x6B2_0007);
    let mut v = g.bytes(FORGED_LEN);
    v[off..off + PAGE_SIZE].copy_from_slice(&image);
    let mut m = keyonly_input();
    m.put(FORGED_KEY, 2_000_000, Kind::Value, &v);
    m
}
