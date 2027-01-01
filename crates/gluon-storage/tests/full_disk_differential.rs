//! The read-only differential. For every crash image of a workload shaped as
//! `crash.rs`'s (the same options, key universe and op mix: puts, deletes and
//! batches, synced or not, flushes and compactions; a power cut at a random op
//! or none; a power loss, a process crash, or both; opens cut at random and
//! crashed again), a read-only open of a fork of the image must show exactly
//! the key/value set a read-write open of another fork shows, and must perform
//! zero mutating ops (open, reads and close). If the read-write open fails, the
//! read-only one must fail too, and the reverse.
//!
//! The generator is a copy of `crash.rs`'s rather than a shared module, so
//! that `crash.rs` stays unchanged with its knobs off. With
//! `GLUON_AUDIT_KNOBS=tears` the images also carry zero extension and
//! partial process writes.
//!
//! Seeds: `GLUON_AUDIT_SEEDS` (default 200), `GLUON_AUDIT_SEED=n` replays
//! one. A failure names its seed.

mod audit_util;
mod full_disk_util;

use std::path::Path;
use std::sync::Arc;

use audit_util::{Knobs, open_ops};
use full_disk_util::*;
use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

const CYCLES: u32 = 6;
const MAX_OPS: u64 = 200;

fn universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"\x00".to_vec(),
        b"a".to_vec(),
        b"a\x00".to_vec(),
        b"\xff".to_vec(),
        vec![0xFF; 8],
        vec![b'm'; 300],
    ];
    for i in 0..41 {
        u.push(format!("key{i:03}").into_bytes());
    }
    u
}

fn rand_value(rng: &mut SimRng) -> Vec<u8> {
    let n = match rng.below(16) {
        0 => 0,
        1 => 300 + rng.below(700),
        _ => 1 + rng.below(40),
    };
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

fn rand_key(rng: &mut SimRng, u: &[Vec<u8>]) -> Vec<u8> {
    let n = if rng.chance(1, 2) { 10 } else { u.len() };
    u[rng.below(n as u64) as usize].clone()
}

/// `crash.rs`'s options; the reserve is the default (`None`: the formula
/// for these sizes).
fn options(seed: u64) -> Options {
    let mut r = SimRng::new(seed ^ 0x0505_0505);
    let mut o = Options::plain();
    o.memtable_bytes = 1024 + r.below(3072) as usize;
    o.wal_segment_bytes = 1024 + r.below(4096);
    let _ = 128 + r.below(512) as usize; // keeps the draws after it
    o.table_bytes = 1024 + r.below(3072);
    o.l0_compaction_trigger = 2 + r.below(3) as usize;
    o.level_base_bytes = 4096 + r.below(8192);
    o.level_multiplier = 2 + r.below(3);
    o.sync_writes = r.chance(1, 2);
    o
}

fn open_rw(fs: &SimFs, o: &Options) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), o.clone())
}

fn crash(fs: &SimFs, rng: &mut SimRng) -> SimFs {
    match rng.below(3) {
        0 => fs.crash(CrashKind::PowerLoss, rng),
        1 => fs.crash(CrashKind::Process, rng),
        _ => fs
            .crash(CrashKind::Process, rng)
            .crash(CrashKind::PowerLoss, rng),
    }
}

/// What a store shows: a full scan and a `get` of every key of the
/// universe; or the open's error.
type Seen = Result<(Vec<(Vec<u8>, Vec<u8>)>, Vec<Option<Vec<u8>>>), String>;

fn seen(db: &Db, u: &[Vec<u8>]) -> Seen {
    let all = visible(db).map_err(|e| format!("scan: {e}"))?;
    let gets = u
        .iter()
        .map(|k| db.get(k).map_err(|e| format!("get: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((all, gets))
}

/// The differential on one crash image (left untouched: both opens run on
/// forks).
fn differential(img: &SimFs, o: &Options, u: &[Vec<u8>], ctx: &str) {
    let ro = img.fork();
    let rw = img.fork();
    let got = without_mutation(&ro, |fs| {
        match Db::open(Arc::new(fs.clone()), Path::new(DIR), read_only(o.clone())) {
            Ok(db) => {
                let s = seen(&db, u);
                let c = db.close().map_err(|e| format!("close: {e}"));
                s.and_then(|s| c.map(|()| s))
            }
            Err(e) => Err(format!("open: {e}")),
        }
    });
    let got = match got {
        Ok(g) => g,
        Err((g, why)) => panic!(
            "{ctx}: the read-only open must perform zero mutating ops; it did: {why} \
             (it returned {})",
            if g.is_ok() { "Ok" } else { "an error" }
        ),
    };
    let want: Seen = match open_rw(&rw, o) {
        Ok(db) => seen(&db, u),
        Err(e) => Err(format!("open: {e}")),
    };
    match (&got, &want) {
        (Ok(g), Ok(w)) => {
            if g != w {
                panic!(
                    "{ctx}: the read-only open shows {} pairs, the read-write open {} \
                     (first difference: {:?})",
                    g.0.len(),
                    w.0.len(),
                    g.0.iter()
                        .zip(&w.0)
                        .position(|(a, b)| a != b)
                        .or_else(|| (g.1 != w.1).then_some(usize::MAX))
                );
            }
        }
        (Err(_), Err(_)) => {}
        _ => panic!(
            "{ctx}: the read-only and read-write opens disagree: read-only {:?}, read-write {:?}",
            got.as_ref().map(|g| g.0.len()),
            want.as_ref().map(|w| w.0.len())
        ),
    }
}

fn run_seed(seed: u64, knobs: &Knobs) -> u64 {
    let mut rng = SimRng::new(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0x5032);
    let u = universe();
    let o = options(seed);
    let mut fs = knobs.sim();
    let mut images = 0u64;
    let mut db = Some(open_rw(&fs, &o).unwrap_or_else(|e| panic!("first open: {e}")));
    for cycle in 0..CYCLES {
        let ctx = format!("cycle {cycle}");
        let d = db.take().unwrap();
        let n_ops = rng.below(MAX_OPS);
        if rng.chance(2, 3) {
            fs.cut_power_after(rng.below(400));
        }
        for _ in 0..n_ops {
            let r = match rng.below(20) {
                0..=7 => {
                    let k = rand_key(&mut rng, &u);
                    let v = rand_value(&mut rng);
                    let mut b = WriteBatch::new();
                    b.put(&k, &v);
                    d.write(&b, rng.chance(1, 4)).map(drop)
                }
                8..=10 => {
                    let k = rand_key(&mut rng, &u);
                    let mut b = WriteBatch::new();
                    b.delete(&k);
                    d.write(&b, rng.chance(1, 4)).map(drop)
                }
                11..=15 => {
                    let mut b = WriteBatch::new();
                    for _ in 0..1 + rng.below(8) {
                        let k = rand_key(&mut rng, &u);
                        if rng.chance(7, 10) {
                            b.put(&k, &rand_value(&mut rng));
                        } else {
                            b.delete(&k);
                        }
                    }
                    d.write(&b, rng.chance(1, 4)).map(drop)
                }
                16..=17 => d.flush(),
                18 => d.compact(),
                _ => d.sync_wal(),
            };
            if let Err(e) = r {
                assert!(
                    fs.is_powered_off(),
                    "{ctx}: an op failed with power on: {e}"
                );
                break;
            }
        }
        drop(d);
        let mut img = crash(&fs, &mut rng);
        loop {
            differential(&img, &o, &u, &format!("{ctx}, image {images}"));
            images += 1;
            // Reopen, the open itself cut at random now and then.
            let aimed = rng.chance(1, 3);
            if aimed {
                let total = open_ops(&img, |f| open_rw(f, &o).is_ok());
                img.cut_power_after(rng.below(total + 1));
            }
            let r = open_rw(&img, &o);
            if img.is_powered_off() {
                drop(r);
                img = crash(&img, &mut rng);
                continue;
            }
            if aimed {
                img.cut_power_after(u64::MAX);
            }
            db = Some(r.unwrap_or_else(|e| panic!("{ctx}: reopen: {e}")));
            break;
        }
        fs = img;
    }
    drop(db);
    images
}

/// A read-only open shows what a read-write open shows, and writes nothing.
#[test]
fn read_only_open_matches_read_write_on_every_crash_image() {
    let knobs = Knobs::from_env();
    let images = std::cell::Cell::new(0u64);
    let seeds = std::cell::Cell::new(0u64);
    for_each_seed(
        "read_only_open_matches_read_write_on_every_crash_image",
        200,
        |seed| {
            images.set(images.get() + run_seed(seed, &knobs));
            seeds.set(seeds.get() + 1);
        },
    );
    eprintln!("{} seeds, {} crash images", seeds.get(), images.get());
    assert!(
        images.get() >= seeds.get() * u64::from(CYCLES),
        "fixture: fewer crash images than cycles"
    );
}
