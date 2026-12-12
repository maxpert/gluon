//! Spike P4: the SIMD read path over `GB2` key pages (`groups::fast`) and
//! its file source (`groups::frames`), tested differentially.
//!
//! - Gets, at the detected SIMD level and at scalar, from memory and from a
//!   file through a small page cache, against P3's scalar `Reader::get` on
//!   every table, for hits at every version's seq, misses and edge keys.
//! - Scans (selective and whole-group fetch, SIMD masks and the
//!   entry-by-entry oracle, with and without a filter) against the
//!   `BTreeMap` model.
//! - Corrupt key pages give `Ok` or `Corruption`, never a panic.
//!
//! `GLUON_P3_SEEDS` / `GLUON_P3_SEED` widen or replay the seeds (shared
//! with the P3 tests).

mod groups_util;

use std::path::PathBuf;

use gluon_lab::groups::fast::{
    FastIndex, Fetch, Hit, MemSrc, ScanOut, ScanSpec, Scratch, Src, get, scan,
};
use gluon_lab::groups::frames::FileSrc;
use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::fs::{Fs, StdFs};
use gluon_storage::key::key_hash;
use groups_util::*;

fn levels() -> Vec<&'static Kernels> {
    let mut v = vec![Kernels::for_level(SimdLevel::Scalar).unwrap()];
    let best = SimdLevel::detect();
    if best != SimdLevel::Scalar {
        v.push(Kernels::for_level(best).unwrap());
    }
    v
}

/// The configurations: shapes × a few `(C, O)` pairs, with large values in
/// one of them.
fn configs() -> Vec<(Shape, usize, usize, bool)> {
    let mut v = Vec::new();
    for shape in SHAPES {
        for (c, o) in [(0, 0), (1024, 0), (2048, 256)] {
            v.push((shape, c, o, false));
        }
    }
    v.push((Shape::Sequential, 512, 64, true));
    v
}

/// Keys to probe: every stored key, misses, and edge keys.
fn probe_keys(m: &Model, shape: Shape, rng: &mut SimRng) -> Vec<Vec<u8>> {
    let mut keys: Vec<Vec<u8>> = m.0.keys().cloned().collect();
    for _ in 0..200 {
        keys.push(shape_miss(shape, rng, m.0.len() as u64));
    }
    keys.push(Vec::new());
    keys.push(vec![0x00]);
    keys.push(vec![0xFF; 40]);
    if let Some(k) = m.0.keys().next() {
        let mut short = k.clone();
        short.pop();
        keys.push(short);
        let mut long = k.clone();
        long.push(0);
        keys.push(long);
    }
    keys
}

/// Snapshots to probe `key` at: latest, every version's seq and one below.
fn snapshots(m: &Model, key: &[u8]) -> Vec<Seq> {
    let mut s = vec![MAX_SEQ, 1];
    if let Some(vs) = m.0.get(key) {
        for std::cmp::Reverse(q) in vs.keys() {
            s.push(*q);
            s.push(q - 1);
        }
    }
    s
}

fn reader_get(
    r: &Reader<'_>,
    t: &GroupTable,
    key: &[u8],
    snap: Seq,
) -> Option<(Seq, ValueKind, Vec<u8>)> {
    r.get(&t.fence, key, snap)
        .unwrap_or_else(|e| panic!("Reader::get: {e}"))
        .map(|e| (e.seq, e.kind, e.value))
}

fn fast_get<S: Src>(
    src: &mut S,
    idx: &FastIndex,
    key: &[u8],
    snap: Seq,
    k: &Kernels,
    out: &mut Vec<u8>,
) -> Option<(Seq, ValueKind, Vec<u8>)> {
    get(src, idx, key, snap, k, out)
        .unwrap_or_else(|e| panic!("fast get: {e}"))
        .map(|Hit { seq, kind }| (seq, kind, out.clone()))
}

/// A scratch file for one table, removed on drop.
struct TempTable(PathBuf);

impl TempTable {
    fn write(t: &GroupTable, tag: &str) -> TempTable {
        let dir = std::env::temp_dir().join(format!(
            "gluon-p4-test-{}-{tag}-{:x}",
            std::process::id(),
            key_hash(tag.as_bytes())
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.gp4");
        let _ = std::fs::remove_file(&path);
        let fs = StdFs;
        let mut w = fs.create(&path).unwrap();
        for p in &t.pages {
            w.append(p.bytes()).unwrap();
        }
        w.sync().unwrap();
        TempTable(path)
    }

    fn src(&self, t: &GroupTable, budget: usize, g: u32) -> FileSrc {
        let f = StdFs.open(&self.0).unwrap();
        FileSrc::new(f, &t.meta, t.pages.len(), budget, budget, g)
    }
}

impl Drop for TempTable {
    fn drop(&mut self) {
        if let Some(d) = self.0.parent() {
            let _ = std::fs::remove_dir_all(d);
        }
    }
}

#[test]
fn fast_get_matches_reader_in_memory_and_from_a_file() {
    for seed in seeds() {
        for (ci, (shape, c, o, large)) in configs().into_iter().enumerate() {
            let ctx = format!("seed {seed} shape {shape:?} C {c} O {o} large {large}");
            let m = random_model(seed * 31 + ci as u64, shape, 400, c, o, large);
            let t = build(&m, c, o, &ctx);
            let r = Reader::open(&t.pages, t.meta).unwrap();
            let idx = FastIndex::build(&t).unwrap();
            let file = TempTable::write(&t, &format!("get-{seed}-{ci}"));
            let mut rng = SimRng::new(seed ^ 0x9E37);
            let keys = probe_keys(&m, shape, &mut rng);
            let mut out = Vec::new();
            let mut checked = 0u64;
            for g in [0u32, 1, 4] {
                // Large values need up to 40 frames for one get.
                let mut fsrc = file.src(&t, 96, g);
                for (ki, key) in keys.iter().enumerate() {
                    for snap in snapshots(&m, key) {
                        let want = reader_get(&r, &t, key, snap);
                        if g == 0 {
                            assert_eq!(
                                want.as_ref().map(|w| (w.0, own_kind(w.1), w.2.clone())),
                                m.get(key, snap),
                                "{ctx}: oracle vs model at {key:02x?} @ {snap}"
                            );
                        }
                        for k in levels() {
                            let mut mem = MemSrc { pages: &t.pages };
                            if g == 0 {
                                let got = fast_get(&mut mem, &idx, key, snap, k, &mut out);
                                assert_eq!(
                                    got,
                                    want,
                                    "{ctx}: memory {:?} at {key:02x?} @ {snap}",
                                    k.level()
                                );
                            }
                            // The file source at every gap, for every other key
                            // (keeps the test short).
                            if ki % 2 == 0 {
                                let got = fast_get(&mut fsrc, &idx, key, snap, k, &mut out);
                                assert_eq!(
                                    got,
                                    want,
                                    "{ctx}: file g={g} {:?} at {key:02x?} @ {snap}",
                                    k.level()
                                );
                            }
                            checked += 1;
                        }
                    }
                }
                assert!(fsrc.io.reads > 0, "{ctx}: the file source read nothing");
                assert!(fsrc.cache().len() <= 96);
            }
            assert!(checked > 1000, "{ctx}: only {checked} probes");
        }
    }
}

fn own_kind(k: ValueKind) -> Kind {
    if k == ValueKind::Tombstone {
        Kind::Tombstone
    } else {
        Kind::Value
    }
}

/// The model's scan: the first `limit` visible entries with key `>= start`
/// at `snap`, those passing `filter`.
fn model_scan(
    m: &Model,
    start: &[u8],
    snap: Seq,
    limit: usize,
    filter: Option<fn(&[u8]) -> bool>,
) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut out = Vec::new();
    let mut seen = 0;
    for (k, vs) in m.0.range(start.to_vec()..) {
        if seen == limit {
            break;
        }
        let Some((_, (kind, v))) = vs.range(std::cmp::Reverse(snap)..).next() else {
            continue;
        };
        if *kind == Kind::Tombstone {
            continue;
        }
        seen += 1;
        if filter.is_none_or(|f| f(k)) {
            out.push((k.clone(), v.clone()));
        }
    }
    out
}

fn pairs(o: &ScanOut) -> Vec<(Vec<u8>, Vec<u8>)> {
    (0..o.len())
        .map(|i| {
            let (k, v) = o.entry(i).unwrap();
            (k.to_vec(), v.to_vec())
        })
        .collect()
}

fn odd_hash(k: &[u8]) -> bool {
    key_hash(k).is_multiple_of(5)
}

#[test]
fn fast_scan_matches_the_model() {
    for seed in seeds() {
        for (ci, (shape, c, o, large)) in configs().into_iter().enumerate() {
            let ctx = format!("seed {seed} shape {shape:?} C {c} O {o} large {large}");
            let m = random_model(seed * 17 + ci as u64 + 5, shape, 500, c, o, large);
            let t = build(&m, c, o, &ctx);
            let idx = FastIndex::build(&t).unwrap();
            let file = TempTable::write(&t, &format!("scan-{seed}-{ci}"));
            let mut rng = SimRng::new(seed ^ 0x5CA9);
            let all: Vec<&Vec<u8>> = m.0.keys().collect();
            let max_seq =
                m.0.values()
                    .flat_map(|v| v.keys())
                    .map(|r| r.0)
                    .max()
                    .unwrap();
            let mut sc = Scratch::default();
            let mut out = ScanOut::default();
            let mut fsrc = file.src(&t, t.pages.len() + 16, 1);
            for trial in 0..60 {
                let start = match trial % 4 {
                    0 => shape_miss(shape, &mut rng, all.len() as u64),
                    1 => Vec::new(),
                    _ => all[rng.below(all.len() as u64) as usize].clone(),
                };
                let snap = if trial % 3 == 0 {
                    1 + rng.below(max_seq)
                } else {
                    MAX_SEQ
                };
                let limit = [1usize, 7, 50, 300][trial % 4];
                let filter: Option<fn(&[u8]) -> bool> =
                    if trial % 2 == 0 { None } else { Some(odd_hash) };
                let want = model_scan(&m, &start, snap, limit, filter);
                for fetch in [Fetch::Selective, Fetch::WholeGroup] {
                    for simd in [false, true] {
                        for k in levels() {
                            let spec = ScanSpec {
                                start: &start,
                                snapshot: snap,
                                limit,
                                filter,
                                fetch,
                                simd,
                            };
                            let what = format!(
                                "{ctx}: trial {trial} {fetch:?} simd {simd} {:?} from {start:02x?} @ {snap} limit {limit}",
                                k.level()
                            );
                            let mut mem = MemSrc { pages: &t.pages };
                            let st = scan(&mut mem, &idx, &spec, k, &mut sc, &mut out)
                                .unwrap_or_else(|e| panic!("{what}: memory: {e}"));
                            assert_eq!(pairs(&out), want, "{what}: memory");
                            assert_eq!(st.returned as usize, want.len(), "{what}");
                            scan(&mut fsrc, &idx, &spec, k, &mut sc, &mut out)
                                .unwrap_or_else(|e| panic!("{what}: file: {e}"));
                            assert_eq!(pairs(&out), want, "{what}: file");
                        }
                    }
                }
            }
        }
    }
}

/// The file source reads a cold key page with its whole group when the run
/// is at most `g + 1` pages, and otherwise the key page alone, then the
/// value's pages; a second get of the same key reads nothing.
#[test]
fn file_source_reads_follow_the_gap_rule() {
    // 64 B values at C = 0: runs of a few pages.
    let mut m = Model::default();
    for i in 0..2000u64 {
        let mut k = (2 * i).to_be_bytes().to_vec();
        k.extend([0u8; 8]);
        m.put(&k, i + 1, Kind::Value, &[i as u8; 64]);
    }
    let t = build(&m, 0, 0, "gap rule");
    let idx = FastIndex::build(&t).unwrap();
    let file = TempTable::write(&t, "gap");
    let k = Kernels::for_level(SimdLevel::Scalar).unwrap();
    let run0 = idx.run(0);
    assert!(run0 >= 2, "test bug: run of {run0} pages");
    let key = m.0.keys().nth(3).unwrap().clone();
    let mut out = Vec::new();
    for g in [0u32, run0 - 1, run0 + 3] {
        let mut s = file.src(&t, 512, g);
        get(&mut s, &idx, &key, MAX_SEQ, k, &mut out)
            .unwrap()
            .unwrap();
        let whole = run0 <= g + 1;
        let want_reads = if whole { 1 } else { 2 };
        assert_eq!(s.io.reads, want_reads, "g {g}, run {run0}");
        let before = s.io;
        get(&mut s, &idx, &key, MAX_SEQ, k, &mut out)
            .unwrap()
            .unwrap();
        assert_eq!(s.io, before, "a cached get reads nothing");
        assert_eq!(out, vec![3u8; 64]);
    }
}

/// Corrupt key pages: every get and scan gives `Ok` or `Corruption`, never
/// a panic, in memory (no checksum on cached frames) and from a file (the
/// checksum catches the flip).
#[test]
fn corrupt_key_pages_never_panic() {
    let mut rng = SimRng::new(0xC0DE);
    for (ci, (shape, c, o, large)) in configs().into_iter().enumerate() {
        let m = random_model(ci as u64 + 99, shape, 200, c, o, large);
        let clean = build(&m, c, o, "corrupt");
        let idx = FastIndex::build(&clean).unwrap();
        let keys: Vec<Vec<u8>> = m.0.keys().cloned().collect();
        for _ in 0..120 {
            let mut t = GroupTable {
                pages: clean.pages.clone(),
                meta: clean.meta,
                fence: clean.fence.clone(),
            };
            let kp = clean.fence[rng.below(clean.fence.len() as u64) as usize].page as usize;
            for _ in 0..1 + rng.below(4) {
                let at = rng.below(PAGE_SIZE as u64) as usize;
                t.pages[kp].bytes_mut()[at] ^= 1 << rng.below(8);
            }
            let mut out = Vec::new();
            let mut sc = Scratch::default();
            let mut so = ScanOut::default();
            for k in levels() {
                for key in keys.iter().step_by(7) {
                    let mut mem = MemSrc { pages: &t.pages };
                    if let Err(e) = get(&mut mem, &idx, key, MAX_SEQ, k, &mut out) {
                        assert!(matches!(e, Error::Corruption(_)), "{e}");
                    }
                }
                for simd in [false, true] {
                    for fetch in [Fetch::Selective, Fetch::WholeGroup] {
                        let start = &keys[rng.below(keys.len() as u64) as usize];
                        let spec = ScanSpec {
                            start,
                            snapshot: MAX_SEQ,
                            limit: 100,
                            filter: None,
                            fetch,
                            simd,
                        };
                        let mut mem = MemSrc { pages: &t.pages };
                        if let Err(e) = scan(&mut mem, &idx, &spec, k, &mut sc, &mut so) {
                            assert!(matches!(e, Error::Corruption(_)), "{e}");
                        }
                    }
                }
            }
        }
    }
}

/// The file source rejects a corrupt key page or run page by its checksum
/// or `rhash`.
#[test]
fn file_source_verifies_pages() {
    let mut m = Model::default();
    for i in 0..600u64 {
        let mut k = (2 * i).to_be_bytes().to_vec();
        k.extend([0u8; 8]);
        m.put(&k, i + 1, Kind::Value, &[i as u8; 300]);
    }
    let t = build(&m, 0, 0, "verify");
    let idx = FastIndex::build(&t).unwrap();
    let key = m.0.keys().nth(2).unwrap().clone();
    let k = Kernels::for_level(SimdLevel::Scalar).unwrap();
    // Flip a byte of the key page, then of its first run page.
    for victim in [0usize, 1] {
        let mut bad = GroupTable {
            pages: t.pages.clone(),
            meta: t.meta,
            fence: t.fence.clone(),
        };
        bad.pages[victim].bytes_mut()[100] ^= 0x40;
        let file = TempTable::write(&bad, &format!("verify-{victim}"));
        let mut s = file.src(&bad, 64, 0);
        let got = get(&mut s, &idx, &key, MAX_SEQ, k, &mut Vec::new());
        assert!(
            matches!(got, Err(Error::Corruption(_))),
            "page {victim}: {got:?}"
        );
    }
}
