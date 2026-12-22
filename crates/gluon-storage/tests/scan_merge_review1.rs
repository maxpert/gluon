//! The scan merge: key prefixes kept between decodes, and ties on equal
//! internal keys.
//!
//! - **Key prefixes.** `TableIter` keeps a block's common prefix in its key
//!   buffers between decodes from the same block, tagged with a per-block
//!   number that `seek` must bump. A seek that lands in another block whose
//!   prefix differs must not reuse the old prefix. The test decodes, re-seeks
//!   into other blocks and into the same block, at every SIMD level, and
//!   checks every key and value against the model.
//! - **Ties.** On equal internal keys `(key, seq)` the earlier (newer) source
//!   wins, as in the oracle of `scan_merge_diff.rs`. Unique seqs rule this out
//!   in a real store, but the order must still be the oracle's exactly.

use std::path::Path;
use std::sync::Arc;

use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::{Kind, MAX_SEQ, Seq};
use gluon_storage::memtable::Memtable;
use gluon_storage::testing::{
    ScanSource, Table, TableBuilder, TableOptions, scan_sources, table_path,
};

fn fs() -> Arc<dyn Fs> {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new("db")).unwrap();
    fs
}

/// `(key, seq, value)` in internal order.
type Model = Vec<(Vec<u8>, Seq, Vec<u8>)>;

/// Groups of keys whose common prefixes differ in bytes and in length,
/// in small blocks, so neighbouring blocks have different block prefixes.
fn model() -> Model {
    let mut m = Vec::new();
    for g in 0u8..12 {
        let stem: Vec<u8> = std::iter::repeat_n(b'a' + g, 2 + (g as usize * 3) % 9).collect();
        for i in 0..20u32 {
            let mut k = stem.clone();
            k.extend_from_slice(format!("{i:03}").as_bytes());
            let seq = 1 + u64::from(g) * 100 + u64::from(i);
            let v = format!("v{g}:{i}:{}", "x".repeat(i as usize % 7)).into_bytes();
            m.push((k, seq, v));
        }
    }
    m
}

fn write(fs: &Arc<dyn Fs>, number: u64, m: &Model, block_bytes: usize) {
    let path = table_path(Path::new("db"), number);
    let opts = TableOptions {
        block_bytes,
        ..TableOptions::default()
    };
    let mut b = TableBuilder::new(fs, &path, number, opts).unwrap();
    for (k, seq, v) in m {
        b.add(k, *seq, Kind::Value, v).unwrap();
    }
    b.finish().unwrap();
}

/// Decode, then re-seek to keys in other blocks and in the current
/// block, comparing every entry with the model.
#[test]
fn table_iter_reseek_into_other_and_same_block_decodes_exactly() {
    let fs = fs();
    let m = model();
    for (number, block_bytes) in [(1u64, 128usize), (2, 256), (3, 1)] {
        write(&fs, number, &m, block_bytes);
        for level in SimdLevel::available() {
            let kernels = Kernels::for_level(level).unwrap();
            let path = table_path(Path::new("db"), number);
            let t = Table::open_with_kernels(&fs, &path, number, kernels).unwrap();
            assert!(t.block_count() > 4, "the test needs several blocks");
            let mut it = t.iter();
            // Seek targets: forward and backward across blocks, the same
            // key again, a neighbour in the same block, keys between
            // groups and past the end.
            let mut targets: Vec<Vec<u8>> = Vec::new();
            for &i in &[0usize, 45, 3, 4, 200, 120, 121, 239, 60, 61, 100, 7] {
                targets.push(m[i].0.clone());
            }
            targets.push(b"b".to_vec());
            targets.push(b"zzzz".to_vec());
            targets.push(Vec::new());
            for (step, target) in targets.iter().enumerate() {
                it.seek(target).unwrap();
                let from = m.partition_point(|(k, _, _)| k.as_slice() < target.as_slice());
                let take = 1 + step % 9;
                for j in 0..take {
                    let got = it.next().unwrap();
                    let want = m.get(from + j);
                    let ctx = format!(
                        "table {number} (block_bytes {block_bytes}), {}: seek {:?}, entry {j}",
                        level.name(),
                        String::from_utf8_lossy(target)
                    );
                    match (got, want) {
                        (None, None) => break,
                        (Some(e), Some((k, seq, v))) => {
                            assert_eq!(
                                (&e.key, e.seq, e.kind, &e.value),
                                (k, *seq, Kind::Value, v),
                                "{ctx}"
                            );
                        }
                        (g, w) => panic!("{ctx}: got {g:?}, want {w:?}"),
                    }
                }
            }
        }
    }
}

/// The same `(key, seq)` in several sources with different values: the
/// earliest source's value is returned, whatever kind of source holds it
/// and however many sources there are.
#[test]
fn equal_internal_keys_go_to_the_earliest_source() {
    let fs = fs();
    let kernels = gluon_simd::kernels();
    let mem = |entries: &[(&[u8], Seq, &[u8])]| {
        let m = Arc::new(Memtable::new());
        for (k, s, v) in entries {
            m.insert(k, *s, Kind::Value, v);
        }
        m
    };
    let table = |number: u64, entries: &[(&[u8], Seq, &[u8])]| {
        let m: Model = entries
            .iter()
            .map(|(k, s, v)| (k.to_vec(), *s, v.to_vec()))
            .collect();
        write(&fs, number, &m, 4096);
        Table::open(&fs, &table_path(Path::new("db"), number), number).unwrap()
    };

    // Two sources up to eight; the duplicate sits in sources `a < b`, and
    // unrelated keys fill the others.
    let mut number = 10;
    for n in 2..=8usize {
        for a in 0..n {
            for b in a + 1..n {
                for tables in [false, true] {
                    let sources: Vec<ScanSource> = (0..n)
                        .map(|i| {
                            let name = format!("src{i}");
                            let (key, seq): (&[u8], Seq) = if i == a || i == b {
                                (b"dup-key-longer-than-8", 7)
                            } else {
                                (b"other", 100 + i as u64)
                            };
                            let entries: [(&[u8], Seq, &[u8]); 2] = [
                                (b"aaa", 1000 + i as u64, b"filler"),
                                (key, seq, name.as_bytes()),
                            ];
                            if tables && i % 2 == 1 {
                                number += 1;
                                ScanSource::Table(table(number, &entries))
                            } else {
                                ScanSource::Mem(mem(&entries))
                            }
                        })
                        .collect();
                    let got = scan_sources(sources, MAX_SEQ, b"dup", Some(b"dup\xff"), 10, kernels)
                        .unwrap();
                    assert_eq!(
                        got,
                        vec![(
                            b"dup-key-longer-than-8".to_vec(),
                            format!("src{a}").into_bytes()
                        )],
                        "{n} sources, duplicate in {a} and {b}, tables {tables}"
                    );
                }
            }
        }
    }
    // A short key (decided by length, not `mismatch`) as well.
    let sources = vec![
        ScanSource::Mem(mem(&[(b"k", 5, b"first")])),
        ScanSource::Mem(mem(&[(b"k", 5, b"second")])),
    ];
    let got = scan_sources(sources, MAX_SEQ, b"", None, 10, kernels).unwrap();
    assert_eq!(got, vec![(b"k".to_vec(), b"first".to_vec())]);
}
