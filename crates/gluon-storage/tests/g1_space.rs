//! Space of `GB2` tables against the older `GB1` layout: the expected
//! useful-byte shares of table [`K1`] at `S` = 0, and a lower bound that a
//! builder which pads each run value to a page cannot meet.
//!
//! **Method.** One version per key, every value of a cell the same
//! length. Useful bytes are key bytes plus value bytes; stored bytes are
//! `(group_pages + large_pages) × 4,096`. Index, fence, filter and footer are
//! not counted.
//! - `C` = 0: the builder at `(C, O, tie, S, R)` = (0, 0, 75, 0, 2).
//! - The `GB1`-style baseline: the same builder at (2,048, 0, 0, 0, 2), each
//!   value over 2,048 B replaced by a 16-byte stand-in, plus `ceil(len /
//!   4,096)` overflow pages per such value.
//!
//! **Two runs.**
//! - [`y1_k1_shares_small_cells`] (default): 2 MiB cells. Shapes 2 and 3
//!   must land within [`TOL_SHAPED`] points of [`K1`] and shape 1
//!   within [`TOL_RANDOM`]. Random keys of a smaller set share fewer prefix
//!   bytes, so a key page holds a few entries fewer than in the 128 MiB cells
//!   [`K1`] was measured with (at 512 B values: 137.6 entries per key page at
//!   16 MiB, 143.1 at 128 MiB), and a run cell's share moves with how its run
//!   rounds up to whole pages (144 x 512 B is exactly 18 pages; 138 x 512 B is
//!   17.25, padded to 18): 93.6% against 97.1% in [`K1`], at 2 MiB and at 16
//!   MiB alike. The other random cells are within 1.4 points.
//!   `gluon-lab/tests/g1_parity.rs` runs the same harness with the lab crate's
//!   builder and checks that both builders write the same bytes for these
//!   cells.
//! - [`y1_k1_full_size_report`] (`#[ignore]`, a measurement): the same key
//!   generator at 128 MiB per cell (`GLUON_Y1_MIB` to change it), which must
//!   equal [`K1`] to its printed precision, ±0.051 points, and the real `GB1`
//!   table size (8 KiB blocks, every value inline, no filter bits) printed
//!   alongside.

mod g1_util;

use std::path::Path;
use std::sync::Arc;

use g1_util::named;
use g1_util::*;

/// Tolerance, in points of useful share, for shapes 2 and 3 in small cells.
const TOL_SHAPED: f64 = 1.0;
/// Tolerance for shape 1 (random 16 B keys) in small cells.
const TOL_RANDOM: f64 = 4.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KShape {
    Random16,
    Sequential16,
    /// Shape 3 with this many ids per entity.
    Tenant30(u64),
}

impl KShape {
    fn key_len(self) -> usize {
        match self {
            KShape::Random16 | KShape::Sequential16 => 16,
            KShape::Tenant30(_) => 30,
        }
    }
}

/// Expected shares at 128 MiB per cell: value length, shape, the `GB1`-style
/// share and the `C` = 0 share, in percent.
const K1: [(usize, KShape, f64, f64); 27] = [
    (16, KShape::Random16, 78.9, 57.0),
    (16, KShape::Sequential16, 90.9, 71.9),
    (16, KShape::Tenant30(183), 102.8, 102.8),
    (64, KShape::Random16, 87.9, 71.3),
    (64, KShape::Sequential16, 93.7, 88.8),
    (64, KShape::Tenant30(90), 103.3, 103.3),
    (100, KShape::Random16, 90.6, 82.1),
    (100, KShape::Sequential16, 90.6, 85.0),
    (100, KShape::Tenant30(65), 103.1, 94.5),
    (256, KShape::Random16, 93.0, 95.5),
    (256, KShape::Sequential16, 93.0, 97.4),
    (256, KShape::Tenant30(30), 97.8, 101.1),
    (512, KShape::Random16, 90.2, 97.1),
    (512, KShape::Sequential16, 90.2, 98.6),
    (512, KShape::Tenant30(16), 92.6, 100.4),
    (1100, KShape::Random16, 81.7, 97.7),
    (1100, KShape::Sequential16, 81.7, 98.3),
    (1100, KShape::Tenant30(8), 82.8, 100.3),
    (1536, KShape::Random16, 75.8, 98.4),
    (1536, KShape::Sequential16, 75.8, 99.4),
    (1536, KShape::Tenant30(6), 76.5, 99.7),
    (4500, KShape::Random16, 54.8, 98.4),
    (4500, KShape::Sequential16, 54.9, 98.4),
    (4500, KShape::Tenant30(2), 55.0, 98.7),
    (8000, KShape::Random16, 97.4, 97.8),
    (8000, KShape::Sequential16, 97.4, 97.8),
    (8000, KShape::Tenant30(2), 97.6, 98.0),
];

/// `n` distinct keys, sorted. Shape 3 takes its ids per entity from the shape.
fn make_keys(shape: KShape, n: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = SimRng::new(seed);
    let mut keys: Vec<Vec<u8>> = match shape {
        KShape::Random16 => {
            let mut k = Vec::with_capacity(n + n / 64);
            while k.len() < n {
                let mut v = Vec::with_capacity(16);
                for _ in 0..2 {
                    v.extend_from_slice(&rng.next_u64().to_be_bytes());
                }
                k.push(v);
                if k.len() == n {
                    k.sort_unstable();
                    k.dedup();
                }
            }
            k
        }
        KShape::Sequential16 => (0..n as u64)
            .map(|i| {
                let mut k = (2 * (1000 + i)).to_be_bytes().to_vec();
                k.extend([0u8; 8]);
                k
            })
            .collect(),
        KShape::Tenant30(per) => {
            let mut k = Vec::with_capacity(n);
            'outer: for t in 0..16u64 {
                for e in 0..1000u64 {
                    for j in 0..per {
                        if k.len() == n {
                            break 'outer;
                        }
                        k.push(format!("tenant{t:03}:entity{e:05}:{:08}", 3 * j).into_bytes());
                    }
                }
            }
            k
        }
    };
    keys.sort_unstable();
    keys
}

/// Fills `buf` with the `len`-byte value of entry `i`.
fn fill_value(buf: &mut Vec<u8>, len: usize, i: u64) {
    buf.clear();
    let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    while buf.len() < len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        buf.extend_from_slice(&x.to_le_bytes());
    }
    buf.truncate(len);
}

/// Pages of a build of `keys` with `len`-byte values (`stand_in` replaces
/// the value length when set): `(key_pages, group_pages, large_pages)`.
fn build_pages(keys: &[Vec<u8>], len: usize, c: BuilderConfig) -> (u64, u64, u64) {
    let mut b = GroupBuilder::new(c, ID).expect("new");
    let mut v = Vec::with_capacity(len);
    for (i, k) in keys.iter().enumerate() {
        fill_value(&mut v, len, i as u64);
        b.add(k, 1_000_000 + i as u64, Kind::Value, &v)
            .unwrap_or_else(|e| panic!("add: {e}"));
    }
    let r = b.finish().expect("finish");
    (
        u64::from(r.key_pages),
        u64::from(r.group_pages),
        u64::from(r.large_pages),
    )
}

/// `(GB1-style share, C = 0 share, entries per key page at C = 0)` of one
/// cell of `mib` MiB.
fn cell(len: usize, shape: KShape, mib: u64) -> (f64, f64, f64) {
    let n = (mib << 20).div_ceil((shape.key_len() + len) as u64) as usize;
    let keys = make_keys(shape, n, 0x000B_0000 + len as u64);
    let useful = (n * (shape.key_len() + len)) as f64;
    let (kp, gp, lp) = build_pages(&keys, len, cfg(0, 0, 75, 0, 2));
    let c0 = useful / ((gp + lp) * PAGE_SIZE as u64) as f64;
    let overflow = len > 2048;
    let (_, data, _) = build_pages(
        &keys,
        if overflow { 16 } else { len },
        cfg(2048, 0, 0, 0, 2),
    );
    let ovf = if overflow {
        n as u64 * len.div_ceil(PAGE_SIZE) as u64
    } else {
        0
    };
    let gb1 = useful / ((data + ovf) * PAGE_SIZE as u64) as f64;
    (100.0 * gb1, 100.0 * c0, n as f64 / kp as f64)
}

#[test]
fn space_v1_bound() {
    named::space_v1_bound();
}

#[test]
fn y1_k1_shares_small_cells() {
    let mut bad = Vec::new();
    for (len, shape, k1_gb1, k1_c0) in K1 {
        let (gb1, c0, per_page) = cell(len, shape, 2);
        let tol = if shape == KShape::Random16 {
            TOL_RANDOM
        } else {
            TOL_SHAPED
        };
        println!(
            "{len:>5} B {shape:?}: GB1-style {gb1:.1}% (expected {k1_gb1}), C=0 {c0:.1}% (expected {k1_c0}), {per_page:.1} entries per key page"
        );
        if (gb1 - k1_gb1).abs() > tol || (c0 - k1_c0).abs() > tol {
            bad.push(format!(
                "{len} B {shape:?}: GB1-style {gb1:.1}% vs {k1_gb1}%, C=0 {c0:.1}% vs {k1_c0}% (tolerance {tol})"
            ));
        }
    }
    assert!(bad.is_empty(), "cells off table K1:\n{}", bad.join("\n"));
}

/// The real `GB1` table bytes for the cell (8 KiB blocks, values inline,
/// filter at its minimum of one block), on `SimFs`.
fn gb1_table_bytes(keys: &[Vec<u8>], len: usize) -> u64 {
    use gluon_storage::fs::{Fs, SimFs};
    use gluon_storage::testing::{TableBuilder, TableOptions};
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new("y1")).expect("dir");
    let opts = TableOptions {
        filter_millibits_per_key: 0,
        ..TableOptions::default()
    };
    let mut b = TableBuilder::new(&fs, Path::new("y1/0000000000000001.gtb"), 1, opts)
        .expect("TableBuilder::new");
    let mut v = Vec::with_capacity(len);
    for (i, k) in keys.iter().enumerate() {
        fill_value(&mut v, len, i as u64);
        b.add(k, 1_000_000 + i as u64, Kind::Value, &v)
            .expect("add");
    }
    b.finish().expect("finish").size
}

#[test]
#[ignore = "measurement: 128 MiB cells; run by hand on a RAM disk"]
fn y1_k1_full_size_report() {
    let mib = env_count("GLUON_Y1_MIB", 128);
    println!(
        "| value B | shape | entries | GB1-style | expected | C=0 | expected | entries / key page | GB1 table B / useful B |"
    );
    println!("|---:|---|---:|---:|---:|---:|---:|---:|---:|");
    let mut bad = Vec::new();
    for (len, shape, k1_gb1, k1_c0) in K1 {
        let n = (mib << 20).div_ceil((shape.key_len() + len) as u64) as usize;
        let (gb1, c0, per_page) = cell(len, shape, mib);
        let keys = make_keys(shape, n, 0x000B_0000 + len as u64);
        let useful = (n * (shape.key_len() + len)) as f64;
        let m0 = gb1_table_bytes(&keys, len) as f64 / useful;
        println!(
            "| {len} | {shape:?} | {n} | {gb1:.2}% | {k1_gb1}% | {c0:.2}% | {k1_c0}% | {per_page:.1} | {m0:.3} |"
        );
        // The table's printed precision. 0.051, not 0.05: 64 B sequential16 at
        // C = 0 is 134,217,760 / 151,060,480 = 88.850%, listed as 88.8%.
        if mib == 128 && ((gb1 - k1_gb1).abs() > 0.051 || (c0 - k1_c0).abs() > 0.051) {
            bad.push(format!(
                "{len} B {shape:?}: {gb1:.2}/{c0:.2} vs {k1_gb1}/{k1_c0}"
            ));
        }
    }
    assert!(
        bad.is_empty(),
        "shares at 128 MiB differ from the expected ones:\n{}",
        bad.join("\n")
    );
}
