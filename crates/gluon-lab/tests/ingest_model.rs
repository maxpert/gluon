//! Spike P2, acceptance 1 to 3 (`the design notes`).
//!
//! 1. **Differential** (`a1_*`). Seeded sequences of puts and deletes with
//!    seals interleaved, explicit and forced by a full buffer. After every
//!    seal and at the end, `Ingest::get` on every key and a full
//!    `Ingest::iter` equal a `BTreeMap` model, and M0 (`Db` on `SimFs`, fed
//!    the same sequence and flushed at every seal) equals the same model.
//!    Single probes run between writes. Every frozen run is also checked:
//!    strictly `(key ascending, seq descending)`, and its pages carry the
//!    design 03 §1.2 and §1.3 fields that the entries determine.
//! 2. **Byte identity** (`a2_*`). `SealSort::Scalar` and `SealSort::Simd`
//!    at every available level build byte-identical runs.
//! 3. **Canary** (`a3_*`). `SealSort::PrefixOnlyCanary`, the SIMD sort
//!    without its full-key fallback on prefix ties, fails the differential
//!    check of test 1 on key shape 3 (`tenant:entity:id`), both with the
//!    run checks and with `get` and `iter` against the model alone.
//!
//! Seeds: `GLUON_INGEST_SEEDS=n` runs seeds `0..n` (defaults per test,
//! small enough for well under 60 s in release); `GLUON_INGEST_SEED=s`
//! replays one seed. `GLUON_INGEST_OPS` sets operations per seed. Every
//! failure prints its seed.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use gluon_lab::ingest::{
    ActiveBuffer, FrozenRun, Ingest, MAX_KEY_LEN, MAX_VALUE_LEN, PAGE_SIZE, RunEntry, SealSort,
};
use gluon_simd::SimdLevel;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::Kind;
use gluon_storage::{Db, Options};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

// ---------------------------------------------------------------------------
// Seeds

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|v| {
        v.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name}={v:?} is not a u64"))
    })
}

/// `GLUON_INGEST_SEED` alone if set, else `0..GLUON_INGEST_SEEDS` (default
/// `default_count`).
fn seeds(default_count: u64) -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_INGEST_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_INGEST_SEEDS").unwrap_or(default_count)).collect()
}

fn ops_per_seed() -> usize {
    env_u64("GLUON_INGEST_OPS").unwrap_or(1500) as usize
}

/// Prints the seed if the test panics while it is alive (a `todo!`, an
/// `expect`, an index out of bounds), so every failure names its seed.
struct SeedGuard(String);

impl Drop for SeedGuard {
    fn drop(&mut self) {
        if std::thread::panicking() {
            eprintln!("FAILED at {} (replay with GLUON_INGEST_SEED)", self.0);
        }
    }
}

// ---------------------------------------------------------------------------
// Key shapes

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shape {
    /// D01 shape 2: 16 random bytes.
    Random16,
    /// The `gluon-bench` key: big-endian `2 i` in 8 bytes, then 8 zero
    /// bytes, mostly written in ascending order.
    Sequential16,
    /// D01 shape 3: `tenant:entity:id`, 48 to 51 bytes. Keys of one tenant
    /// and entity share at least 39 bytes, so any fixed-width prefix of up
    /// to 16 bytes past the buffer's common prefix ties.
    Tenant,
    /// Empty, `FF` runs, 1,024-byte keys, keys that prefix each other.
    Edge,
}

const SHAPES: [Shape; 4] = [
    Shape::Random16,
    Shape::Sequential16,
    Shape::Tenant,
    Shape::Edge,
];

/// Buffer capacities: small ones force many seals.
const CAPACITIES: [usize; 3] = [8 << 10, 32 << 10, 256 << 10];

fn bench_key(i: u64) -> Vec<u8> {
    let mut k = vec![0u8; 16];
    k[..8].copy_from_slice(&(2 * i).to_be_bytes());
    k
}

const ENTITIES: [&str; 3] = [
    "entity-customer-orders",
    "entity-customer-invoices",
    "entity-customer-addresses",
];

fn tenant_key(rng: &mut SimRng) -> Vec<u8> {
    let t = rng.below(4);
    let e = ENTITIES[rng.below(ENTITIES.len() as u64) as usize];
    let id = rng.below(10_000_000_000);
    format!("tenant-{t:04}:{e}:id-{id:010}").into_bytes()
}

fn edge_fixed() -> Vec<Vec<u8>> {
    let mut v: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x00],
        vec![0x00, 0x00],
        vec![0x7F],
        vec![0x80],
        vec![0x80, 0x00],
        vec![0xFF],
        vec![0xFF; 2],
        vec![0xFF; 7],
        vec![0xFF; 8],
        vec![0xFF; 9],
        vec![0xFF; 16],
        vec![0xFF; 17],
        vec![0xFF; MAX_KEY_LEN - 1],
        vec![0xFF; MAX_KEY_LEN],
        b"a".to_vec(),
        b"a\0".to_vec(),
        b"aa".to_vec(),
        b"ab".to_vec(),
        vec![b'a'; MAX_KEY_LEN],
    ];
    let mut k = vec![0xFF; MAX_KEY_LEN];
    k[MAX_KEY_LEN - 1] = 0xFE;
    v.push(k);
    let mut k = vec![b'a'; MAX_KEY_LEN];
    k[MAX_KEY_LEN - 1] = b'b';
    v.push(k);
    let mut k = vec![b'a'; 900];
    k.push(0x00);
    v.push(k);
    v
}

fn edge_random(rng: &mut SimRng) -> Vec<u8> {
    const BYTES: [u8; 5] = [0x00, 0x7F, 0x80, 0xFF, b'a'];
    let len = if rng.chance(1, 4) {
        MAX_KEY_LEN - rng.below(24) as usize
    } else {
        rng.below(13) as usize
    };
    (0..len)
        .map(|_| BYTES[rng.below(BYTES.len() as u64) as usize])
        .collect()
}

/// `(pool, absent)`: keys the sequence writes, and keys it never writes
/// (probed for misses). Disjoint.
fn key_pool(rng: &mut SimRng, shape: Shape, n: usize) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    if shape == Shape::Sequential16 {
        let pool = (0..n as u64).map(bench_key).collect();
        // Odd numbers sit between written keys, plus keys past both ends.
        let mut absent: Vec<Vec<u8>> = (0..(n / 4) as u64)
            .map(|i| {
                let mut k = vec![0u8; 16];
                k[..8].copy_from_slice(&(2 * i * 4 + 1).to_be_bytes());
                k
            })
            .collect();
        absent.push(bench_key(n as u64 + 7));
        absent.push(vec![0xFF; 16]);
        return (pool, absent);
    }
    let want = n + n / 4;
    let mut seen = BTreeSet::new();
    let mut order = Vec::new();
    if shape == Shape::Edge {
        for k in edge_fixed() {
            if seen.insert(k.clone()) {
                order.push(k);
            }
        }
    }
    let mut tries = 0;
    while order.len() < want {
        tries += 1;
        assert!(
            tries < 1_000_000,
            "shape {shape:?} cannot supply {want} keys"
        );
        let k = match shape {
            Shape::Random16 => (0..16).map(|_| rng.next_u64() as u8).collect(),
            Shape::Tenant => tenant_key(rng),
            Shape::Edge => edge_random(rng),
            Shape::Sequential16 => unreachable!(),
        };
        if seen.insert(k.clone()) {
            order.push(k);
        }
    }
    // Interleave so the edge fixtures land in both halves.
    let mut pool = Vec::new();
    let mut absent = Vec::new();
    for (i, k) in order.into_iter().enumerate() {
        if i % 5 == 4 && absent.len() < want - n {
            absent.push(k);
        } else {
            pool.push(k);
        }
    }
    (pool, absent)
}

fn value(rng: &mut SimRng, shape: Shape) -> Vec<u8> {
    let len = match shape {
        Shape::Edge => {
            const LENS: [usize; 7] = [0, 1, 7, 8, 100, MAX_VALUE_LEN - 1, MAX_VALUE_LEN];
            if rng.chance(1, 2) {
                LENS[rng.below(LENS.len() as u64) as usize]
            } else {
                rng.below(MAX_VALUE_LEN as u64 + 1) as usize
            }
        }
        _ => 100,
    };
    (0..len).map(|_| rng.next_u64() as u8).collect()
}

fn pool_size(shape: Shape) -> usize {
    match shape {
        Shape::Edge => 60,
        _ => 200,
    }
}

// ---------------------------------------------------------------------------
// Formatting for failure messages

fn hex(b: &[u8]) -> String {
    const MAX: usize = 48;
    let mut s: String = b.iter().take(MAX).map(|x| format!("{x:02x}")).collect();
    if b.len() > MAX {
        s.push_str(&format!("..(+{} B)", b.len() - MAX));
    }
    format!("[{}] {s}", b.len())
}

fn opt_hex(v: Option<&[u8]>) -> String {
    v.map_or_else(|| "None".to_string(), hex)
}

fn pair_hex(p: Option<&(Vec<u8>, Vec<u8>)>) -> String {
    p.map_or_else(
        || "end".to_string(),
        |(k, v)| format!("({} => {})", hex(k), hex(v)),
    )
}

fn compare_pairs(what: &str, got: &[(Vec<u8>, Vec<u8>)], want: &Model) -> Result<(), String> {
    let want: Vec<(Vec<u8>, Vec<u8>)> = want.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    if got == want.as_slice() {
        return Ok(());
    }
    let i = got
        .iter()
        .zip(&want)
        .position(|(a, b)| a != b)
        .unwrap_or(got.len().min(want.len()));
    Err(format!(
        "{what}: {} pairs, model {}; first difference at {i}: got {}, model {}",
        got.len(),
        want.len(),
        pair_hex(got.get(i)),
        pair_hex(want.get(i)),
    ))
}

// ---------------------------------------------------------------------------
// Run checks

fn le16(p: &[u8], off: usize) -> u64 {
    u64::from(u16::from_le_bytes([p[off], p[off + 1]]))
}

fn le32(p: &[u8], off: usize) -> u64 {
    u64::from(u32::from_le_bytes(p[off..off + 4].try_into().unwrap()))
}

fn le64(p: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(p[off..off + 8].try_into().unwrap())
}

fn align8(x: u64) -> u64 {
    x.div_ceil(8) * 8
}

fn lcp(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Checks one frozen run: entry order, entry count, payload within the
/// buffer capacity, and the page fields design 03 §1.2 and §1.3 fix from
/// the entries alone. Not checked: the checksum (its seed needs a store
/// uuid and nonce the spike does not have), heads, hints, tags and key
/// heap contents (P1 owns the page builder).
fn check_run(run: &FrozenRun, capacity: Option<usize>) -> Result<Vec<RunEntry>, String> {
    let id = run.object_id();
    let entries: Vec<RunEntry> = run.iter().collect();
    if entries.is_empty() || run.is_empty() {
        return Err(format!("run {id}: empty run"));
    }
    if entries.len() != run.len() {
        return Err(format!(
            "run {id}: iter yields {} entries, len() is {}",
            entries.len(),
            run.len()
        ));
    }
    for (i, w) in entries.windows(2).enumerate() {
        let ordered = w[0].key < w[1].key || (w[0].key == w[1].key && w[0].seq > w[1].seq);
        if !ordered {
            return Err(format!(
                "run {id}: entries {i} and {} out of (key asc, seq desc) order: {} seq {} then {} seq {}",
                i + 1,
                hex(&w[0].key),
                w[0].seq,
                hex(&w[1].key),
                w[1].seq
            ));
        }
    }
    for (i, e) in entries.iter().enumerate() {
        if e.seq == 0 {
            return Err(format!("run {id}: entry {i} has seq 0"));
        }
        if e.kind == Kind::Tombstone && !e.value.is_empty() {
            return Err(format!("run {id}: tombstone {i} carries a value"));
        }
    }
    if let Some(cap) = capacity {
        let payload: usize = entries.iter().map(|e| e.key.len() + e.value.len()).sum();
        if payload > cap {
            return Err(format!(
                "run {id}: {payload} key and value bytes from a buffer of capacity {cap}"
            ));
        }
    }
    check_pages(run, &entries)?;
    Ok(entries)
}

fn check_pages(run: &FrozenRun, entries: &[RunEntry]) -> Result<(), String> {
    let id = run.object_id();
    let bytes = run.bytes();
    let pages = run.page_count();
    if pages == 0 || bytes.len() != pages * PAGE_SIZE {
        return Err(format!(
            "run {id}: {} bytes for {pages} pages of {PAGE_SIZE}",
            bytes.len()
        ));
    }
    let mut at = 0usize;
    for (pno, p) in bytes.as_chunks::<PAGE_SIZE>().0.iter().enumerate() {
        let e = |m: String| Err(format!("run {id} page {pno}: {m}"));
        // Trailer (§1.2).
        if le64(p, 0xFE8) != id {
            return e(format!("trailer object_id {}", le64(p, 0xFE8)));
        }
        if le32(p, 0xFF0) != pno as u64 {
            return e(format!("trailer page_no {}", le32(p, 0xFF0)));
        }
        if p[0xFF4] != 1 || p[0xFF5] != 0 || le16(p, 0xFF6) != 0 {
            return e(format!(
                "trailer page_type {} codec {} reserved {}",
                p[0xFF4],
                p[0xFF5],
                le16(p, 0xFF6)
            ));
        }
        // Header (§1.3).
        if p[0x00] != 0x02 || p[0x01] != 0 || p[0x09] != 0 {
            return e(format!(
                "layout {:#x} kind {} ilevel {}",
                p[0x00], p[0x01], p[0x09]
            ));
        }
        let n = le16(p, 0x04) as usize;
        if !(1..=256).contains(&n) || at + n > entries.len() {
            return e(format!(
                "n = {n} with {} of {} entries left",
                entries.len() - at,
                entries.len()
            ));
        }
        let page = &entries[at..at + n];
        if le16(p, 0x16) != 0 || le32(p, 0x28) != 0 || p[0x2C..0x40].iter().any(|&b| b != 0) {
            return e("reserved or aux header bytes are not zero".into());
        }
        // Flags.
        let flags = le16(p, 0x02);
        if flags & !0x3F != 0 {
            return e(format!("unknown flag bits {flags:#x}"));
        }
        let unique = page.windows(2).all(|w| w[0].key != w[1].key);
        let tomb = page.iter().any(|x| x.kind == Kind::Tombstone);
        let cont_prev = at > 0 && entries[at - 1].key == page[0].key;
        let cont_next = at + n < entries.len() && entries[at + n].key == page[n - 1].key;
        let want_flags = u64::from(unique)
            | (u64::from(cont_prev) << 2)
            | (u64::from(cont_next) << 3)
            | (u64::from(tomb) << 4);
        // Bit 1 (ALL_PLAIN) depends on head bytes; not checked here.
        if flags & !0x02 != want_flags {
            return e(format!(
                "flags {flags:#x}, want {want_flags:#x} (bit 1 ignored)"
            ));
        }
        // Sequence range and width.
        let seq_base = page.iter().map(|x| x.seq).min().unwrap();
        let seq_max = page.iter().map(|x| x.seq).max().unwrap();
        if le64(p, 0x18) != seq_base || le64(p, 0x20) != seq_max {
            return e(format!(
                "seq_base {} seq_max {}, want {seq_base} {seq_max}",
                le64(p, 0x18),
                le64(p, 0x20)
            ));
        }
        let diff = seq_max - seq_base;
        let want_w: u64 = [0u64, 1, 2, 4, 8]
            .into_iter()
            .find(|&w| w == 8 || diff < 1u64 << (8 * w))
            .unwrap();
        let seq_w = u64::from(p[0x08]);
        if seq_w != want_w {
            return e(format!(
                "seq_w {seq_w}, want {want_w} for a range of {diff}"
            ));
        }
        // Common prefix and heap lengths.
        let cp = lcp(&page[0].key, &page[n - 1].key);
        if le16(p, 0x06) as usize != cp {
            return e(format!("cp_len {}, want {cp}", le16(p, 0x06)));
        }
        let want_k = cp + page.iter().map(|x| x.key.len() - cp).sum::<usize>();
        let want_v: usize = page.iter().map(|x| x.value.len()).sum();
        let (kheap_len, vheap_len) = (le16(p, 0x10), le16(p, 0x14));
        if kheap_len as usize != want_k || vheap_len as usize != want_v {
            return e(format!(
                "kheap_len {kheap_len} vheap_len {vheap_len}, want {want_k} {want_v}"
            ));
        }
        // Section offsets: each at the next multiple of 8, in order.
        let groups_end = 0x80 + 128 * n.div_ceil(16) as u64;
        let seq_off = if seq_w == 0 { 0 } else { align8(groups_end) };
        let seq_end = if seq_w == 0 {
            groups_end
        } else {
            seq_off + seq_w * n as u64
        };
        let vend_off = align8(seq_end);
        let kheap_off = align8(vend_off + 2 * n as u64);
        let vheap_off = align8(kheap_off + kheap_len);
        let got_offs = [le16(p, 0x0A), le16(p, 0x0C), le16(p, 0x0E), le16(p, 0x12)];
        let want_offs = [seq_off, vend_off, kheap_off, vheap_off];
        if got_offs != want_offs {
            return e(format!(
                "seq/vend/kheap/vheap offsets {got_offs:?}, want {want_offs:?}"
            ));
        }
        let end = (vheap_off + vheap_len) as usize;
        if end > 0xFE8 {
            return e(format!("value heap ends at {end:#x}, past 0xFE8"));
        }
        if p[end..0xFE8].iter().any(|&b| b != 0) {
            return e(format!("payload bytes {end:#x}..0xFE8 are not zero"));
        }
        // Columns: kinds, seqs and values decode to the entries.
        for (i, x) in page.iter().enumerate() {
            let kind_byte = p[0x80 + 128 * (i / 16) + 0x70 + i % 16];
            let want_kind = match x.kind {
                Kind::Value => 0,
                Kind::Tombstone => 1,
            };
            if kind_byte & 0x07 != want_kind {
                return e(format!("entry {i}: kind byte {kind_byte:#x}"));
            }
            if seq_w > 0 {
                let w = seq_w as usize;
                let o = seq_off as usize + i * w;
                let mut d = [0u8; 8];
                d[..w].copy_from_slice(&p[o..o + w]);
                if seq_base + u64::from_le_bytes(d) != x.seq {
                    return e(format!("entry {i}: seq column gives a different seq"));
                }
            }
            let vstart = if i == 0 {
                0
            } else {
                le16(p, vend_off as usize + 2 * (i - 1)) as usize
            };
            let vend = le16(p, vend_off as usize + 2 * i) as usize;
            let vo = vheap_off as usize;
            if vstart > vend
                || vend > vheap_len as usize
                || p[vo + vstart..vo + vend] != x.value[..]
            {
                return e(format!("entry {i}: value column gives a different value"));
            }
        }
        at += n;
    }
    if at != entries.len() {
        return Err(format!(
            "run {id}: pages hold {at} entries, iter yields {}",
            entries.len()
        ));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Acceptance 1: the differential run

/// Whether [`run_differential`] also inspects each frozen run's order and
/// pages, or only compares `get` and `iter` with the model and M0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RunChecks {
    On,
    Off,
}

/// One seeded sequence against the model and M0. `Err` names the first
/// disagreement; the caller adds the seed.
fn run_differential(
    seed: u64,
    shape: Shape,
    sort: SealSort,
    ops: usize,
    run_checks: RunChecks,
) -> Result<(), String> {
    let mut rng = SimRng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5032);
    let capacity = CAPACITIES[rng.below(CAPACITIES.len() as u64) as usize];
    let (pool, absent) = key_pool(&mut rng, shape, pool_size(shape));
    let probes: Vec<Vec<u8>> = pool.iter().chain(&absent).cloned().collect();

    let mut ing = Ingest::new(capacity, sort);
    let db = Db::open(
        Arc::new(SimFs::new()),
        Path::new("/m0"),
        Options {
            sync_writes: false,
            ..Options::default()
        },
    )
    .map_err(|e| format!("M0 open: {e}"))?;
    let mut model = Model::new();
    let mut cursor = 0usize;
    let mut last_seq = 0u64;
    let ctx = |step: usize, m: String| format!("capacity {capacity}, step {step}: {m}");

    let pick = |rng: &mut SimRng, cursor: &mut usize| -> Vec<u8> {
        if shape == Shape::Sequential16 && rng.chance(4, 5) {
            *cursor += 1;
            pool[(*cursor - 1) % pool.len()].clone()
        } else {
            pool[rng.below(pool.len() as u64) as usize].clone()
        }
    };

    for step in 0..ops {
        let runs_before = ing.frozen().len();
        let r = rng.below(100);
        if r < 55 {
            let k = pick(&mut rng, &mut cursor);
            let v = value(&mut rng, shape);
            let seq = ing
                .put(&k, &v)
                .map_err(|e| ctx(step, format!("put({}): {e:?}", hex(&k))))?;
            if seq <= last_seq {
                return Err(ctx(step, format!("put seq {seq} after {last_seq}")));
            }
            last_seq = seq;
            db.put(&k, &v)
                .map_err(|e| ctx(step, format!("M0 put: {e}")))?;
            model.insert(k, v);
        } else if r < 75 {
            let k = if rng.chance(1, 10) {
                absent[rng.below(absent.len() as u64) as usize].clone()
            } else {
                pick(&mut rng, &mut cursor)
            };
            let seq = ing
                .delete(&k)
                .map_err(|e| ctx(step, format!("delete({}): {e:?}", hex(&k))))?;
            if seq <= last_seq {
                return Err(ctx(step, format!("delete seq {seq} after {last_seq}")));
            }
            last_seq = seq;
            db.delete(&k)
                .map_err(|e| ctx(step, format!("M0 delete: {e}")))?;
            model.remove(&k);
        } else if r < 97 {
            let k = &probes[rng.below(probes.len() as u64) as usize];
            point_check(&ing, &db, &model, k).map_err(|m| ctx(step, m))?;
            continue;
        } else {
            let sealed = ing.seal().is_some();
            if sealed != (runs_before + 1 == ing.frozen().len()) {
                return Err(ctx(step, "seal() result disagrees with frozen()".into()));
            }
        }
        let used = ing.active().used();
        if used > capacity {
            return Err(ctx(
                step,
                format!("active buffer uses {used} of {capacity}"),
            ));
        }
        let runs_after = ing.frozen().len();
        if runs_after != runs_before {
            if runs_after != runs_before + 1 {
                return Err(ctx(
                    step,
                    format!("one write or seal went from {runs_before} to {runs_after} runs"),
                ));
            }
            db.flush()
                .map_err(|e| ctx(step, format!("M0 flush: {e}")))?;
            let runs = ing.frozen();
            if runs.len() > 1 && runs[0].object_id() <= runs[1].object_id() {
                return Err(ctx(step, "frozen() is not newest first".into()));
            }
            if run_checks == RunChecks::On {
                check_run(&runs[0], Some(capacity)).map_err(|m| ctx(step, m))?;
            }
            full_check(&ing, &db, &model, &probes).map_err(|m| ctx(step, m))?;
        }
    }
    full_check(&ing, &db, &model, &probes).map_err(|m| ctx(ops, format!("at the end: {m}")))?;
    ing.seal();
    db.flush().map_err(|e| ctx(ops, format!("M0 flush: {e}")))?;
    if !ing.active().is_empty() {
        return Err(ctx(
            ops,
            "active buffer not empty after the final seal".into(),
        ));
    }
    if run_checks == RunChecks::On {
        for run in ing.frozen() {
            check_run(run, Some(capacity)).map_err(|m| ctx(ops, format!("final seal: {m}")))?;
        }
    }
    full_check(&ing, &db, &model, &probes)
        .map_err(|m| ctx(ops, format!("after the final seal: {m}")))
}

fn point_check(ing: &Ingest, db: &Db, model: &Model, k: &[u8]) -> Result<(), String> {
    let want = model.get(k).map(Vec::as_slice);
    let got = ing.get(k);
    if got != want {
        return Err(format!(
            "Ingest::get({}) = {}, model {}",
            hex(k),
            opt_hex(got),
            opt_hex(want)
        ));
    }
    let m0 = db.get(k).map_err(|e| format!("M0 get: {e}"))?;
    if m0.as_deref() != want {
        return Err(format!(
            "M0 get({}) = {}, model {}",
            hex(k),
            opt_hex(m0.as_deref()),
            opt_hex(want)
        ));
    }
    Ok(())
}

fn full_check(ing: &Ingest, db: &Db, model: &Model, probes: &[Vec<u8>]) -> Result<(), String> {
    let got: Vec<(Vec<u8>, Vec<u8>)> = ing.iter().collect();
    compare_pairs("Ingest::iter", &got, model)?;
    let m0 = db
        .scan(b"", None, usize::MAX)
        .map_err(|e| format!("M0 scan: {e}"))?;
    compare_pairs("M0 scan", &m0, model)?;
    for k in probes {
        point_check(ing, db, model, k)?;
    }
    Ok(())
}

fn differential(sort: SealSort, default_seeds: u64) {
    let ops = ops_per_seed();
    for seed in seeds(default_seeds) {
        for shape in SHAPES {
            let _g = SeedGuard(format!("seed {seed}, shape {shape:?}, sort {sort:?}"));
            if let Err(m) = run_differential(seed, shape, sort, ops, RunChecks::On) {
                panic!(
                    "seed {seed} (GLUON_INGEST_SEED={seed}), shape {shape:?}, sort {sort:?}: {m}"
                );
            }
        }
    }
}

#[test]
fn a1_differential_scalar_sort_matches_model_and_m0() {
    differential(SealSort::Scalar, 6);
}

#[test]
fn a1_differential_simd_sort_matches_model_and_m0_at_every_level() {
    for level in SimdLevel::available() {
        differential(SealSort::Simd(level), 6);
    }
}

// ---------------------------------------------------------------------------
// Acceptance 2: byte identity

fn every_sort() -> Vec<SealSort> {
    std::iter::once(SealSort::Scalar)
        .chain(SimdLevel::available().into_iter().map(SealSort::Simd))
        .collect()
}

/// Seals `buf` with every sort; all runs must be byte-identical, and the
/// scalar run must pass the run checks.
fn same_bytes_every_sort(buf: &ActiveBuffer, object_id: u64, what: &str) {
    let sorts = every_sort();
    let oracle = buf.seal(object_id, SealSort::Scalar);
    if let Err(m) = check_run(&oracle, Some(buf.capacity())) {
        panic!("{what}: scalar run: {m}");
    }
    for &sort in &sorts[1..] {
        let run = buf.seal(object_id, sort);
        assert_bytes_eq(oracle.bytes(), run.bytes(), &format!("{what}, {sort:?}"));
    }
}

fn assert_bytes_eq(want: &[u8], got: &[u8], what: &str) {
    if want == got {
        return;
    }
    let i = want
        .iter()
        .zip(got)
        .position(|(a, b)| a != b)
        .unwrap_or(want.len().min(got.len()));
    panic!(
        "{what}: run differs from SealSort::Scalar: {} vs {} bytes, first at page {} offset {:#x}",
        got.len(),
        want.len(),
        i / PAGE_SIZE,
        i % PAGE_SIZE
    );
}

#[test]
fn a2_every_sort_builds_identical_runs_from_random_buffers() {
    for seed in seeds(12) {
        for shape in SHAPES {
            let what = format!("seed {seed} (GLUON_INGEST_SEED={seed}), shape {shape:?}");
            let _g = SeedGuard(what.clone());
            let mut rng = SimRng::new(seed ^ 0x00B1_7E1D);
            let (pool, _) = key_pool(&mut rng, shape, pool_size(shape));
            let capacity = 256 << 10;
            let mut buf = ActiveBuffer::with_capacity(capacity);
            let mut seq = 0u64;
            let target = 1 + rng.below(3000);
            while seq < target {
                let k = &pool[rng.below(pool.len() as u64) as usize];
                seq += 1;
                let r = if rng.chance(1, 5) {
                    buf.delete(seq, k)
                } else {
                    buf.put(seq, k, &value(&mut rng, shape))
                };
                if r.is_err() {
                    break;
                }
            }
            same_bytes_every_sort(&buf, seed + 1, &what);
        }
    }
}

#[test]
fn a2_every_sort_builds_identical_runs_through_ingest() {
    for seed in seeds(6) {
        for shape in SHAPES {
            let what = format!("seed {seed} (GLUON_INGEST_SEED={seed}), shape {shape:?}");
            let _g = SeedGuard(what.clone());
            let ingests: Vec<(SealSort, Ingest)> = every_sort()
                .into_iter()
                .map(|sort| {
                    let mut rng = SimRng::new(seed ^ 0x001A_6E57);
                    let (pool, _) = key_pool(&mut rng, shape, pool_size(shape));
                    let mut ing = Ingest::new(8 << 10, sort);
                    for _ in 0..600 {
                        let k = &pool[rng.below(pool.len() as u64) as usize];
                        if rng.chance(1, 5) {
                            ing.delete(k).expect("delete");
                        } else {
                            ing.put(k, &value(&mut rng, shape)).expect("put");
                        }
                        if rng.chance(1, 50) {
                            ing.seal();
                        }
                    }
                    ing.seal();
                    (sort, ing)
                })
                .collect();
            let (_, oracle) = &ingests[0];
            assert!(oracle.frozen().len() > 1, "{what}: expected several runs");
            for (sort, ing) in &ingests[1..] {
                assert_eq!(
                    ing.frozen().len(),
                    oracle.frozen().len(),
                    "{what}, {sort:?}: run count"
                );
                for (i, (a, b)) in oracle.frozen().iter().zip(ing.frozen()).enumerate() {
                    assert_bytes_eq(a.bytes(), b.bytes(), &format!("{what}, {sort:?}, run {i}"));
                }
            }
        }
    }
}

/// Buffers built to defeat a prefix sort: every key ties on any prefix
/// width the implementation might pick, or the order rests on seq alone.
#[test]
fn a2_every_sort_agrees_on_tie_heavy_buffers() {
    let mut rng = SimRng::new(0x7135);
    let cap = 1 << 20;

    // 300 versions of one key, puts and deletes mixed.
    let mut buf = ActiveBuffer::with_capacity(cap);
    for seq in 1..=300u64 {
        if seq % 7 == 0 {
            buf.delete(seq, b"one-key").unwrap();
        } else {
            buf.put(seq, b"one-key", &seq.to_le_bytes()).unwrap();
        }
    }
    same_bytes_every_sort(&buf, 1, "300 versions of one key");

    // 400 keys sharing 900 bytes, differing in the last bytes, random order.
    let mut buf = ActiveBuffer::with_capacity(cap);
    for seq in 1..=400u64 {
        let mut k = vec![b'p'; 900];
        k.extend_from_slice(&rng.below(1000).to_be_bytes());
        buf.put(seq, &k, b"v").unwrap();
    }
    same_bytes_every_sort(&buf, 2, "keys sharing 900 bytes");

    // FF keys of every length 0..=MAX_KEY_LEN in a shuffled order.
    let mut lens: Vec<usize> = (0..=MAX_KEY_LEN).step_by(7).collect();
    lens.push(MAX_KEY_LEN);
    for i in (1..lens.len()).rev() {
        lens.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let mut buf = ActiveBuffer::with_capacity(cap);
    for (i, &len) in lens.iter().enumerate() {
        buf.put(i as u64 + 1, &vec![0xFF; len], &[len as u8])
            .unwrap();
    }
    same_bytes_every_sort(&buf, 3, "FF keys of many lengths");

    // Shape 3 with one tenant and one entity: only the id digits differ.
    let mut buf = ActiveBuffer::with_capacity(cap);
    for seq in 1..=1000u64 {
        let k = format!(
            "tenant-0001:{}:id-{:010}",
            ENTITIES[0],
            rng.below(10_000_000_000)
        );
        buf.put(seq, k.as_bytes(), &[0u8; 100]).unwrap();
    }
    same_bytes_every_sort(&buf, 4, "shape 3, one tenant and entity");
}

// ---------------------------------------------------------------------------
// Acceptance 3: canary

/// The prefix-only sort must be caught by the acceptance 1 check on key
/// shape 3, for every seed and at the scalar and best SIMD levels: with the
/// run checks, and also by `get` and `iter` against the model alone, so the
/// canary is not caught only by this file's inspection of run order. If
/// the canary passes, either shape 3 never ties on the prefix the
/// implementation uses, or the differential check is blind to run order.
#[test]
fn a3_canary_prefix_only_sort_fails_the_differential_check_on_shape_3() {
    let ops = ops_per_seed();
    let mut levels = vec![SimdLevel::Scalar, SimdLevel::detect()];
    levels.dedup();
    for level in levels {
        let sort = SealSort::PrefixOnlyCanary(level);
        for checks in [RunChecks::On, RunChecks::Off] {
            for seed in seeds(4) {
                let what = format!("seed {seed} (GLUON_INGEST_SEED={seed}), {sort:?}, {checks:?}");
                let _g = SeedGuard(format!("canary {what}"));
                match run_differential(seed, Shape::Tenant, sort, ops, checks) {
                    Err(m) => eprintln!("canary {what}: caught as expected: {m}"),
                    Ok(()) => panic!(
                        "{what}: the canary sort passed the differential check on key shape 3"
                    ),
                }
            }
        }
    }
}
