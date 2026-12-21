//! Slice CE size proof for C9b (slice file "Size proof for C9b"; design 06
//! §I.7.1, R23): 1M keys of `gh-all` through the real engine path, then
//! the byte accounting. **`#[ignore]`: the maintainer runs it, with a
//! token,** release, on a RAM disk:
//!
//! ```sh
//! GLUON_CE_CORPUS=<gh-all values, one per line> GLUON_BENCH_DIR=$ram/bench \
//! GLUON_RUN_APPROVAL=<token> scripts/heavy cargo test -p gluon-storage --release \
//!     --test ce_size_proof -- --ignored --nocapture --test-threads 1
//! ```
//!
//! - **Corpus:** `GLUON_CE_CORPUS` names a file of `gh-all` values, one
//!   JSON value per line (`\n` ends a value and is not part of it); the
//!   first `GLUON_CE_KEYS` (default 1,000,000) are used. It may be a FIFO
//!   (`zstd -dc gh-all.zst > fifo`): it is read once, in order.
//! - **Keys:** 16 B, the bench's: value `j` goes to key `j` = `2j` as 8
//!   B big-endian, then 8 zero bytes; written in a seeded order
//!   (`SimRng` seed 1, Fisher-Yates), in batches of 1,000, unsynced.
//! - **Store:** `StdFs` in `$GLUON_BENCH_DIR/ce_size_proof`,
//!   `Options::legacy_runs()` but `inline_value_max` 1,024, `lean_pages` on,
//!   `value_layout: Interleaved { max_back: 4 }` (ILVfinal), compression
//!   `Simdlz` everywhere (per-table dictionaries), `Background::Threads`;
//!   then `compact_all` ("--settle compact").
//! - **Counted:** the table files (`*.gtb`) only. `RESERVE`, the WAL and
//!   the manifest are reported apart and are not in the bar.
//! - **Bar:** table bytes / keys at most 640.06 B (1.055 × Rc's 606.69).
//!   The test fails above it; the maintainer then stops the plan and
//!   takes the accounting to the user.
//! - **Accounting:** each table's pages by footer region (key pages,
//!   value pages and the get map in the group region, the dictionary
//!   region, the large region, filter, range deletes, index, footer), its
//!   dictionaries' bytes and their zero tails, and the stored bytes
//!   against the value pages. Every page must fall in exactly one region
//!   (asserted).
//!
//! Rows: `ce_size_proof row: <name>=<value>`.

mod audit_util;
mod verify_util;

use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::Arc;

use gluon_storage::compress::Codec;
use gluon_storage::db::{Background, ValueLayout};
use gluon_storage::fs::{Fs, SimRng, StdFs};
use gluon_storage::page::PAGE_SIZE;
use gluon_storage::table2::Footer;
use gluon_storage::{Db, Options, WriteBatch};

const BAR: f64 = 640.06;

fn bench_key(j: u64) -> [u8; 16] {
    let mut k = [0u8; 16];
    k[..8].copy_from_slice(&(2 * j).to_be_bytes());
    k
}

#[derive(Debug, Default, Clone, Copy)]
struct Regions {
    key: u64,
    group_other: u64,
    map: u64,
    dict: u64,
    large: u64,
    filter: u64,
    rd: u64,
    index: u64,
    footer: u64,
    unattributed: u64,
    run_value_bytes: u64,
    large_value_bytes: u64,
    dict_bytes: u64,
    packed_raw: u64,
    raw_values: u64,
    raw_keys: u64,
}

impl Regions {
    fn add(&mut self, o: &Regions) {
        let f = |a: &mut u64, b: u64| *a += b;
        f(&mut self.key, o.key);
        f(&mut self.group_other, o.group_other);
        f(&mut self.map, o.map);
        f(&mut self.dict, o.dict);
        f(&mut self.large, o.large);
        f(&mut self.filter, o.filter);
        f(&mut self.rd, o.rd);
        f(&mut self.index, o.index);
        f(&mut self.footer, o.footer);
        f(&mut self.unattributed, o.unattributed);
        f(&mut self.run_value_bytes, o.run_value_bytes);
        f(&mut self.large_value_bytes, o.large_value_bytes);
        f(&mut self.dict_bytes, o.dict_bytes);
        f(&mut self.packed_raw, o.packed_raw);
        f(&mut self.raw_values, o.raw_values);
        f(&mut self.raw_keys, o.raw_keys);
    }
}

/// One table's pages by region (the order `Table2Builder::finish` writes:
/// the group region, the dictionary region, the large region, the filter
/// planes, the range deletes, the get map, the index, the footer): a page
/// claimed by two regions, or by none, is counted in `unattributed`.
fn regions(f: &Footer, pages: u32) -> Regions {
    let p = PAGE_SIZE as u64;
    let mut owner = vec![0u8; pages as usize];
    let mut claim = |first: u32, n: u32, tag: u8| {
        for q in first..first.saturating_add(n).min(pages) {
            owner[q as usize] = if owner[q as usize] == 0 { tag } else { 255 };
        }
    };
    claim(0, f.group_pages, 2);
    claim(f.codec.dict_first, f.codec.dict_pages, 3);
    claim(f.large_first, f.large_pages, 4);
    let filter_pages = f.filter_pages_per_plane * u32::from(f.filter_planes);
    claim(f.filter_first, filter_pages, 5);
    let rd_first = f.filter_first + filter_pages;
    let rd_pages = f.rd.as_ref().map_or(0, |rd| rd.pages);
    claim(rd_first, rd_pages, 6);
    claim(rd_first + rd_pages, f.ilv_map_pages, 9);
    claim(f.index_first, f.index_pages, 7);
    claim(pages - 1, 1, 8);
    let count = |t: u8| owner.iter().filter(|&&o| o == t).count() as u64 * p;
    let key = u64::from(f.key_pages) * p;
    Regions {
        key,
        group_other: count(2).saturating_sub(key),
        map: count(9),
        dict: count(3),
        large: count(4),
        filter: count(5),
        rd: count(6),
        index: count(7),
        footer: count(8),
        unattributed: count(0) + count(255),
        run_value_bytes: f.run_value_bytes,
        large_value_bytes: f.large_value_bytes,
        dict_bytes: f.codec.dicts.iter().map(|d| u64::from(d.len)).sum(),
        packed_raw: f.codec.packed_raw_bytes,
        raw_values: f.raw_value_bytes,
        raw_keys: f.raw_key_bytes,
    }
}

fn file_bytes(dir: &Path, pred: impl Fn(&str) -> bool) -> u64 {
    std::fs::read_dir(dir)
        .expect("read_dir")
        .filter_map(Result::ok)
        .filter(|e| pred(&e.file_name().to_string_lossy()))
        .map(|e| e.metadata().expect("metadata").len())
        .sum()
}

#[test]
#[ignore = "size proof: 1M keys of gh-all; the maintainer runs it with a token"]
fn size_proof_gh_all_1m() {
    let corpus = std::env::var("GLUON_CE_CORPUS").expect("GLUON_CE_CORPUS: the gh-all values file");
    let n: u64 = std::env::var("GLUON_CE_KEYS")
        .ok()
        .map_or(1_000_000, |s| s.trim().parse().expect("GLUON_CE_KEYS"));
    let base = std::env::var("GLUON_BENCH_DIR").expect("GLUON_BENCH_DIR (the RAM disk)");
    let dir = Path::new(&base).join("ce_size_proof");
    let _ = std::fs::remove_dir_all(&dir);
    let mut values: Vec<Vec<u8>> = Vec::with_capacity(n as usize);
    let rd = BufReader::new(std::fs::File::open(&corpus).expect("open the corpus"));
    for line in rd.split(b'\n') {
        if values.len() as u64 == n {
            break;
        }
        values.push(line.expect("read the corpus"));
    }
    assert_eq!(
        values.len() as u64,
        n,
        "the corpus holds fewer than {n} values"
    );
    let mut order: Vec<u64> = (0..n).collect();
    let mut r = SimRng::new(1);
    for i in (1..order.len()).rev() {
        let j = r.below(i as u64 + 1) as usize;
        order.swap(i, j);
    }
    let mut o = Options::legacy_runs();
    o.inline_value_max = 1_024;
    o.lean_pages = true;
    o.value_layout = ValueLayout::Interleaved { max_back: 4 };
    o.compression.codec = Codec::Simdlz;
    o.compression.bottommost_codec = None;
    o.background = Background::Threads;
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    let db = Db::open(Arc::clone(&fs), &dir, o).expect("open");
    for chunk in order.chunks(1_000) {
        let mut b = WriteBatch::new();
        for &j in chunk {
            b.put(&bench_key(j), &values[j as usize]);
        }
        db.write(&b, false).expect("write");
    }
    db.compact_all().expect("compact_all");
    println!(
        "ce_size_proof row: compression_mode={:?}",
        db.compression_mode()
    );
    db.close().expect("close");

    let mut total = Regions::default();
    let mut table_bytes = 0u64;
    let mut tables = 0u64;
    let mut with_dict = 0u64;
    let mut dict_tails = 0u64;
    let mut levels = std::collections::BTreeMap::<usize, u64>::new();
    for t in verify_util::tables(&fs, &dir) {
        let len = t.bytes.len() as u64;
        let f = &t.footer;
        let g = regions(f, t.pages());
        total.add(&g);
        table_bytes += len;
        tables += 1;
        with_dict += u64::from(!f.codec.dicts.is_empty());
        dict_tails += g.dict - g.dict_bytes.min(g.dict);
        *levels.entry(t.level).or_default() += len;
    }
    for (l, b) in &levels {
        println!("ce_size_proof row: level={l} bytes={b}");
    }
    let per = |b: u64| b as f64 / n as f64;
    println!("ce_size_proof row: keys={n} tables={tables} with_dictionary={with_dict}");
    println!(
        "ce_size_proof row: table_bytes={table_bytes} per_key={:.2} bar={BAR}",
        per(table_bytes)
    );
    for (name, b) in [
        ("key_pages", total.key),
        ("value_pages", total.group_other),
        ("get_map", total.map),
        ("dictionary_pages", total.dict),
        ("dictionary_zero_tails", dict_tails),
        ("large_region", total.large),
        ("filter", total.filter),
        ("range_deletes", total.rd),
        ("index", total.index),
        ("footer", total.footer),
        ("unattributed", total.unattributed),
    ] {
        println!(
            "ce_size_proof row: region={name} bytes={b} per_key={:.3}",
            per(b)
        );
    }
    println!(
        "ce_size_proof row: raw_key_bytes={} raw_value_bytes={} packed_raw_bytes={} \
         run_value_bytes={} large_value_bytes={} value_page_slack={}",
        total.raw_keys,
        total.raw_values,
        total.packed_raw,
        total.run_value_bytes,
        total.large_value_bytes,
        total.group_other.saturating_sub(total.run_value_bytes)
    );
    println!(
        "ce_size_proof row: excluded reserve={} wal={} manifest={}",
        file_bytes(&dir, |n| n == "RESERVE"),
        file_bytes(&dir.join("wal"), |n| n.ends_with(".log")),
        file_bytes(&dir, |n| n.starts_with("MANIFEST") || n == "CURRENT")
    );
    assert_eq!(
        total.unattributed, 0,
        "every table page is in exactly one region"
    );
    assert!(
        per(table_bytes) <= BAR,
        "table bytes {:.2} B per key, above the bar of {BAR} (§I.7.1): stop the plan and take \
         the accounting to the user",
        per(table_bytes)
    );
    let _ = std::fs::remove_dir_all(&dir);
}
