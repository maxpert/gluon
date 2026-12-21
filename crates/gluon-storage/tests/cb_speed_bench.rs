//! Slice CB, C4 and C5 speed proofs (design 06 §8.3: "parse ns ≤ 1.02×
//! `main`", "open ns ≤ 1.02×"). `#[ignore]`: the maintainer runs them,
//! release, on a RAM disk, nothing else heavy running, **once on `main`
//! and once on the slice's tree**, and compares the rows. The file uses
//! only APIs `main` has (`Table2Builder`, `Table2::open`, `context()`,
//! `parse_key_page`, `KeyPageView::parse_with_kernels`), so it is copied
//! into a `main` worktree unchanged:
//!
//! ```sh
//! GLUON_RUN_APPROVAL=<token> scripts/heavy cargo test -p gluon-storage --release \
//!     --test cb_speed_bench -- --ignored --nocapture --test-threads 1
//! ```
//!
//! The table is codec 0 (`GLUON_CB_BENCH_KEYS` keys, default 50,000, of
//! 24 B keys and 100 B values, every 16th value 2,000 B in a run), built
//! once by `Table2Builder` into memory. Rows (medians of
//! `GLUON_CB_BENCH_ROUNDS` rounds, default 11, the first a warm-up):
//!
//! - `cb_speed_bench row: cell=parse_key_page ns=<per key page>`
//! - `cb_speed_bench row: cell=view_parse level=<l> ns=<per key page>`
//! - `cb_speed_bench row: cell=open ns=<per Table2::open>` (a `SimFs`
//!   file; the footer, filter and index read and checked).

use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::Kind;
use gluon_storage::page::{KeyPageView, ObjectIdentity, PageBuf, parse_key_page};
use gluon_storage::table2::{MemSink, Table2, Table2Builder, Table2Options};

const ID: ObjectIdentity = ObjectIdentity {
    store_uuid: *b"gluon-cb-bench-!",
    origin_shard: 3,
    object_id: 0x00CB_BE7C,
    nonce: 0x0C0B_0A09_0807_0605,
};

fn env(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(d)
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn table() -> Vec<PageBuf> {
    let n = env("GLUON_CB_BENCH_KEYS", 50_000);
    let mut b = Table2Builder::new(MemSink::default(), Table2Options::default(), ID).unwrap();
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for i in 0..n {
        let len = if i % 16 == 0 { 2000 } else { 100 };
        let v: Vec<u8> = (0..len)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        b.add(format!("cb-bench/{i:016}").as_bytes(), 7, Kind::Value, &v)
            .unwrap();
    }
    b.finish().unwrap().0.pages
}

#[test]
#[ignore]
fn cb_parse_and_open_ns() {
    let rounds = env("GLUON_CB_BENCH_ROUNDS", 11).max(2);
    let pages = table();
    let n = pages.len() as u32;
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new("db")).unwrap();
    let path = Path::new("db").join("t.gtb");
    let mut f = fs.create(&path).unwrap();
    f.append(pages.as_flattened()).unwrap();
    f.sync().unwrap();
    fs.sync_dir(Path::new("db")).unwrap();
    let t = Table2::open(&fs, &path, n, ID).unwrap();
    let cx = t.context();
    // The key pages: the group-region pages the parser accepts.
    let keys: Vec<u32> = (0..cx.group_pages)
        .filter(|&p| parse_key_page(&pages[p as usize], p, &cx).is_ok())
        .collect();
    assert!(keys.len() > 100, "fixture: {} key pages", keys.len());
    println!(
        "cb_speed_bench table: pages={n} key_pages={} group_pages={}",
        keys.len(),
        cx.group_pages
    );

    let mut parse = Vec::new();
    let levels: Vec<&'static gluon_simd::Kernels> = gluon_simd::SimdLevel::available()
        .into_iter()
        .filter_map(|l| gluon_simd::Kernels::for_level(l).ok())
        .collect();
    let mut view: Vec<Vec<f64>> = vec![Vec::new(); levels.len()];
    let mut open = Vec::new();
    for round in 0..rounds {
        let t0 = Instant::now();
        for &p in &keys {
            black_box(parse_key_page(black_box(&pages[p as usize]), p, &cx).is_ok());
        }
        let ns = t0.elapsed().as_nanos() as f64 / keys.len() as f64;
        if round > 0 {
            parse.push(ns);
        }
        for (li, k) in levels.iter().enumerate() {
            let t0 = Instant::now();
            for &p in &keys {
                black_box(
                    KeyPageView::parse_with_kernels(black_box(&pages[p as usize]), p, &cx, k)
                        .is_ok(),
                );
            }
            let ns = t0.elapsed().as_nanos() as f64 / keys.len() as f64;
            if round > 0 {
                view[li].push(ns);
            }
        }
        let opens = 20;
        let t0 = Instant::now();
        for _ in 0..opens {
            black_box(Table2::open(&fs, &path, n, ID).unwrap());
        }
        let ns = t0.elapsed().as_nanos() as f64 / f64::from(opens);
        if round > 0 {
            open.push(ns);
        }
    }
    println!(
        "cb_speed_bench row: cell=parse_key_page ns={:.1}",
        median(&mut parse)
    );
    for (li, k) in levels.iter().enumerate() {
        println!(
            "cb_speed_bench row: cell=view_parse level={} ns={:.1}",
            k.level(),
            median(&mut view[li])
        );
    }
    println!("cb_speed_bench row: cell=open ns={:.0}", median(&mut open));
}
