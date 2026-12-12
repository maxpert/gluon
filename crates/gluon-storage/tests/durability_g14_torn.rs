//! Slice 031, red test 4 (G14, `the design notes`):
//! WAL and manifest framing under tears inside a sector. A device without
//! power-loss protection may persist only a prefix of a 512-byte sector
//! (`SimFs::set_torn_sectors`), or keep and drop whole 4 KiB pages
//! (`SimFs::set_page_tears`). A tear at the tail of unsynced writes reads
//! as a torn tail, never as damage: with `paranoid_checks` on, the open
//! must not refuse with `Corruption`, and it holds every sync-acknowledged
//! write and a prefix of the rest.
//!
//! - **WAL**: per seed, sync-acknowledged writes, then unsynced writes of
//!   mixed sizes (each record its own hand-over), a power loss with both
//!   tear modes, and a paranoid open. A failure prints the seed and the
//!   bytes involved: the first record that differs from what was written
//!   (D), each 512-byte piece of it (bytes kept, then whether the rest is
//!   zeros), whether its 24-byte header and its 8-byte link survived, and
//!   the next intact record (V) after it.
//! - **Manifest**: per seed, a flush whose manifest edit's sync is struck
//!   by a power cut (the edit handed over, not synced), a power loss with
//!   both tear modes, and a paranoid open.
//!
//! # WAL v1 limit (maintainer ruling 1)
//!
//! The strict WAL test is ignored: WAL v1 cannot tell these tails from
//! damage, and the fix is the WAL v2 synced-length watermark (format
//! track). Its seven failing seeds (of 200, release) are the evidence. In
//! each, a record D in the unsynced tail tore inside a sector (a prefix of
//! the sector kept, the rest zeros), a later record V survived intact, and
//! no whole 512-byte piece of D is zero, so `damaged_not_torn` calls it
//! damage. Pieces are D's 512-byte pieces, bytes kept of each.
//!
//! | Seed | D (record, bytes) | D's header | D's link | Pieces kept | V |
//! |---|---|---|---|---|---|
//! | 12 | 7, [9432, 9495) | intact | all zero | 34/63 | 9, intact |
//! | 77 | 9, [17400, 17723) | torn: bytes 4..8 zero (`23010000 01010000` read as `23010000 00000000`) | all zero | 4/8, 239/315 | 10 |
//! | 89 | 3, [1531, 1797) | intact | all zero | 5/5, 31/261 | 4 |
//! | 130 | 11, [11395, 12955) | intact | intact | 313/381, 443/512, 512/512, 155/155 | 12 |
//! | 134 | 5, [3692, 4100) | intact | partly zero (page tear at 4096) | 404/404, 1/4 | 8 |
//! | 135 | 12, [9521, 9600) | all zero | all zero | 0/79 | 14 |
//! | 143 | 12, [10941, 11015) | torn: seq zero | all zero | 8/74 | 13 |
//!
//! A header checksum alone would address only seeds 77, 135 and 143; seed
//! 130 (header and link intact, a body sector's suffix zero) needs the
//! synced-length watermark. Until then the green test applies the
//! harness's rule (`audit_util::open_tolerating_v1_tail`): a paranoid
//! open's refusal is accepted only when every byte the crash changed in
//! the refused segment lies at or past its synced length, and the same
//! image then opens with `paranoid_checks` off, holding every synced
//! write and a prefix of the rest.
//!
//! Seeds: `GLUON_AUDIT_SEEDS` (default 200 in release, 40 in debug);
//! `GLUON_AUDIT_SEED=s` replays one.

mod audit_util;
mod bg_util;

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use audit_util::{is_v1_tail_refusal, seeds, wal_records};
use bg_util::{Ev, HookFs};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::{Db, Error, Options, WriteBatch};

const DIR: &str = "/db";
const SECTOR: usize = 512;

fn opts() -> Options {
    let mut o = Options::default();
    o.memtable_bytes = 1 << 20;
    o.wal_segment_bytes = 1 << 20;
    o.block_bytes = 256;
    o.table_bytes = 1 << 20;
    o.block_cache_bytes = 0;
    o.background = Background::Manual;
    o.reserve_bytes = Some(0);
    o.paranoid_checks = true;
    o
}

fn open(fs: Arc<dyn Fs>) -> gluon_storage::Result<Db> {
    Db::open(fs, Path::new(DIR), opts())
}

fn torn_fs() -> SimFs {
    let fs = SimFs::new();
    fs.set_torn_sectors(true);
    fs.set_page_tears(true);
    fs
}

fn key(i: usize) -> Vec<u8> {
    format!("key{i:05}").into_bytes()
}

/// Values of mixed sizes, so that records start and end anywhere in a
/// sector and some span several.
fn value(i: usize, rng: &mut SimRng) -> Vec<u8> {
    let n = match rng.below(4) {
        0 => 1 + rng.below(40),
        1 => 100 + rng.below(400),
        2 => 500 + rng.below(1100),
        _ => 2000 + rng.below(3000),
    } as usize;
    (0..n).map(|j| (i * 31 + j * 7 + 1) as u8 | 1).collect()
}

fn list_logs(fs: &SimFs) -> Vec<PathBuf> {
    let wal = Path::new(DIR).join("wal");
    fs.list(&wal)
        .unwrap_or_default()
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .map(|n| wal.join(n))
        .collect()
}

/// Describes how `img` (after the power loss) differs from `pre` (the
/// bytes handed to the OS) in the WAL segment at `path`.
fn describe_tear(path: &Path, pre: &[u8], img: &[u8]) -> String {
    let mut out = format!(
        "{}: {} bytes written, {} after the power loss",
        path.display(),
        pre.len(),
        img.len()
    );
    let recs = wal_records(pre);
    let same = |a: usize, b: usize| img.len() >= b && img[a..b] == pre[a..b];
    let Some(d) = recs.iter().position(|&(a, b)| !same(a, b)) else {
        out.push_str("; every record intact");
        return out;
    };
    let (a, b) = recs[d];
    let _ = write!(out, "; D = record {d} at [{a}, {b}) ({} B)", b - a);
    let hdr = same(a, a + 24);
    let link = same(b - 8, b);
    let link_zero = img.len() >= b && img[b - 8..b].iter().all(|&x| x == 0);
    let _ = write!(
        out,
        ", header intact {hdr}, link intact {link}, link all zero {link_zero}"
    );
    let mut s = a;
    out.push_str("; pieces:");
    while s < b {
        let e = ((s / SECTOR + 1) * SECTOR).min(b);
        let kept = (s..e)
            .take_while(|&k| k < img.len() && img[k] == pre[k])
            .count();
        let rest_zero = (s + kept..e).all(|k| k >= img.len() || img[k] == 0);
        let _ = write!(
            out,
            " [{s},{e}) kept {kept}/{} rest zero {rest_zero};",
            e - s
        );
        s = e;
    }
    match recs[d + 1..].iter().position(|&(x, y)| same(x, y)) {
        Some(k) => {
            let (x, y) = recs[d + 1 + k];
            let _ = write!(out, " V = record {} at [{x}, {y}) intact", d + 1 + k);
        }
        None => out.push_str(" no intact record after D"),
    }
    let show = |bytes: &[u8]| -> String {
        bytes
            .iter()
            .take(32)
            .map(|x| format!("{x:02x}"))
            .collect::<Vec<_>>()
            .join("")
    };
    let _ = write!(
        out,
        "; D's first 32 bytes written {} read {}",
        show(&pre[a..b]),
        show(img.get(a..b.min(img.len())).unwrap_or(&[]))
    );
    out
}

/// One WAL seed: `Err` describes a failure. With `tolerate`, a paranoid
/// open's refusal is accepted as a WAL v1 tail refusal (ruling 1) and the
/// image is reopened with `paranoid_checks` off; `Ok(true)` then.
fn wal_seed(seed: u64, tolerate: bool) -> Result<bool, String> {
    let mut rng = SimRng::new(seed ^ 0x1A_7EA2);
    let fs = torn_fs();
    let db = open(Arc::new(fs.clone())).map_err(|e| format!("first open: {e}"))?;
    let synced = 1 + rng.below(12) as usize;
    let unsynced = 2 + rng.below(10) as usize;
    let mut values = Vec::new();
    for i in 0..synced + unsynced {
        let v = value(i, &mut rng);
        let mut b = WriteBatch::new();
        b.put(&key(i), &v);
        db.write(&b, i < synced)
            .map_err(|e| format!("write {i}: {e}"))?;
        values.push(v);
    }
    let pre: Vec<(PathBuf, Vec<u8>)> = list_logs(&fs)
        .into_iter()
        .map(|p| {
            let b = fs.read_all(&p).unwrap_or_default();
            (p, b)
        })
        .collect();
    let img = fs.crash(CrashKind::PowerLoss, &mut rng);
    drop(db);
    let tears = || -> String {
        pre.iter()
            .map(|(p, b)| describe_tear(p, b, &img.read_all(p).unwrap_or_default()))
            .collect::<Vec<_>>()
            .join(" | ")
    };
    let mut refused = false;
    let db = match open(Arc::new(img.clone())) {
        Ok(db) => db,
        Err(e) if tolerate && is_v1_tail_refusal(&img, Path::new(DIR), &e) => {
            refused = true;
            let mut o = opts();
            o.paranoid_checks = false;
            Db::open(Arc::new(img.clone()), Path::new(DIR), o).map_err(|e2| {
                format!(
                    "a v1 tail refusal ({e}), then the open with paranoid_checks off failed: \
                     {e2}; {}",
                    tears()
                )
            })?
        }
        Err(Error::Corruption(e)) => {
            return Err(format!(
                "a paranoid open refused a torn tail with Corruption ({e}); {}",
                tears()
            ));
        }
        Err(e) => return Err(format!("open failed: {e:?}")),
    };
    let got = db
        .scan(b"", None, usize::MAX)
        .map_err(|e| format!("scan: {e}"))?;
    if got.len() < synced || got.len() > synced + unsynced {
        return Err(format!(
            "recovered {} keys; {synced} synced, {} attempted; {}",
            got.len(),
            synced + unsynced,
            tears()
        ));
    }
    for (i, (k, v)) in got.iter().enumerate() {
        if *k != key(i) || *v != values[i] {
            return Err(format!("recovered pair {i} is not the write: not a prefix"));
        }
    }
    Ok(refused)
}

fn run_seeds(name: &str, default: (u64, u64), f: impl Fn(u64) -> Result<(), String>) {
    let list = seeds(if cfg!(debug_assertions) {
        default.0
    } else {
        default.1
    });
    let mut failures = Vec::new();
    for &s in &list {
        if let Err(e) = f(s) {
            failures.push(format!("seed {s}: {e}"));
        }
    }
    for f in failures.iter().take(8) {
        eprintln!("{name}: {f}");
    }
    assert!(
        failures.is_empty(),
        "{name}: {} of {} seeds failed (replay one with GLUON_AUDIT_SEED=n), first: {:#?}",
        failures.len(),
        list.len(),
        &failures[..failures.len().min(3)]
    );
}

/// Red test 4, WAL, strict: a tear inside a sector, or of whole pages, at
/// the tail of unsynced writes reads as torn; a paranoid open never
/// refuses it. Ignored by ruling 1 (module docs): a WAL v1 limit.
#[test]
#[ignore = "WAL v2 synced-length watermark (format track)"]
fn g14_wal_tears_inside_sectors_read_as_torn() {
    run_seeds("g14 wal", (40, 200), |s| wal_seed(s, false).map(|_| ()));
}

/// Red test 4, WAL, under ruling 1: the same seeds, a paranoid open's
/// refusal accepted only as a WAL v1 tail refusal (every byte the crash
/// changed in the refused segment at or past its synced length), after
/// which the image opens with `paranoid_checks` off and holds every synced
/// write and a prefix of the rest.
#[test]
fn g14_wal_tears_inside_sectors_under_the_v1_tail_rule() {
    let refusals = AtomicU64::new(0);
    run_seeds("g14 wal (v1 rule)", (40, 200), |s| {
        let refused = wal_seed(s, true)?;
        refusals.fetch_add(u64::from(refused), Ordering::Relaxed);
        Ok(())
    });
    eprintln!(
        "g14 wal (v1 rule): v1_tail_refusals: {}",
        refusals.load(Ordering::Relaxed)
    );
}

fn is_manifest(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with("MANIFEST-"))
}

/// The mutating ops a flush of `db` on `fs` makes before its manifest
/// edit's sync, measured on a fork.
fn ops_before_manifest_sync(fs: &SimFs, writes: &[(Vec<u8>, Vec<u8>)]) -> Option<u64> {
    let probe = fs.fork();
    let hook = HookFs::over(&probe);
    let db = open(hook.clone()).ok()?;
    for (k, v) in writes {
        let mut b = WriteBatch::new();
        b.put(k, v);
        db.write(&b, true).ok()?;
    }
    let at = Arc::new(Mutex::new(None));
    let a = Arc::clone(&at);
    let sim = probe.clone();
    let base = probe.mutating_ops();
    hook.set_hook(move |ev| {
        if let Ev::Sync(p) = ev
            && is_manifest(p)
        {
            let mut g = a.lock().unwrap_or_else(|e| e.into_inner());
            if g.is_none() {
                *g = Some(sim.mutating_ops() - base);
            }
        }
        Ok(())
    });
    db.flush().ok()?;
    hook.clear_hook();
    at.lock().map_or_else(|e| *e.into_inner(), |g| *g)
}

/// One manifest seed.
fn manifest_seed(seed: u64) -> Result<(), String> {
    let mut rng = SimRng::new(seed ^ 0x3A_11F3);
    let fs = torn_fs();
    // A store with one flush done, closed: the flush under test opens it.
    let mut acked: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    {
        let db = open(Arc::new(fs.clone())).map_err(|e| format!("first open: {e}"))?;
        for i in 0..1 + rng.below(20) as usize {
            let kv = (key(i), value(i, &mut rng));
            let mut b = WriteBatch::new();
            b.put(&kv.0, &kv.1);
            db.write(&b, true).map_err(|e| format!("write: {e}"))?;
            acked.push(kv);
        }
        db.flush().map_err(|e| format!("flush: {e}"))?;
    }
    let more: Vec<(Vec<u8>, Vec<u8>)> = (0..1 + rng.below(20) as usize)
        .map(|j| (key(1000 + j), value(1000 + j, &mut rng)))
        .collect();
    let n =
        ops_before_manifest_sync(&fs, &more).ok_or("the dry run's flush made no manifest sync")?;
    let db = open(Arc::new(fs.clone())).map_err(|e| format!("open: {e}"))?;
    for (k, v) in &more {
        let mut b = WriteBatch::new();
        b.put(k, v);
        db.write(&b, true).map_err(|e| format!("write: {e}"))?;
        acked.push((k.clone(), v.clone()));
    }
    fs.cut_power_after(n);
    if db.flush().is_ok() {
        return Err("the flush succeeded through the cut at its manifest sync".into());
    }
    let img = fs.crash(CrashKind::PowerLoss, &mut rng);
    drop(db);
    let db = match open(Arc::new(img)) {
        Ok(db) => db,
        Err(Error::Corruption(e)) => {
            return Err(format!(
                "a paranoid open refused a torn manifest edit with Corruption: {e}"
            ));
        }
        Err(e) => return Err(format!("open failed: {e:?}")),
    };
    for (k, v) in &acked {
        let got = db.get(k).map_err(|e| format!("get: {e}"))?;
        if got.as_deref() != Some(v.as_slice()) {
            return Err(format!("acked {} lost", String::from_utf8_lossy(k)));
        }
    }
    Ok(())
}

/// Red test 4, manifest: an edit torn inside a sector reads as a torn
/// tail; a paranoid open never refuses it, and every acked write is there.
#[test]
fn g14_manifest_tears_inside_sectors_read_as_torn() {
    run_seeds("g14 manifest", (20, 100), manifest_seed);
}
