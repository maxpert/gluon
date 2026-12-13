//! Slice 039 (G3b): the store identity and every table's nonce survive
//! crashes around create, flush, compaction and the manifest roll.
//!
//! Each seed runs `CYCLES` crash cycles on one `SimFs` timeline. A cycle
//! checks the crash image, opens the store (the first open creates it;
//! some opens are cut at a random fs operation), runs flushes and
//! compactions with keys of 1 KiB under `max_manifest_bytes` = 64 KiB (so
//! the manifest rolls every few dozen flushes; `Background::Inline`), with
//! power cut at a random operation on most cycles, then crashes with
//! `PowerLoss` or `Process`. Every nonce the file system hands out is
//! logged through a wrapper `Fs` (`tests/g3b_util`).
//!
//! The oracle, on every crash image and after every acknowledged open,
//! flush and compaction:
//! - once an open has succeeded, `CURRENT` exists and recovery gives that
//!   store's `Identity`; before that, an image holds no store or one whose
//!   uuid an open then keeps (open never replaces an existing uuid);
//! - a new store's uuid is two `Fs::nonce` draws (each half
//!   little-endian), shard 0, epoch 0;
//! - the current manifest's accepted records start with that `Identity`,
//!   hold it once and no tag 4;
//! - every table's uuid and shard are the store's, its nonce is a logged
//!   draw, and a table number keeps the nonce it was first seen with.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 6), `GLUON_CRASH_SEED=n` replays one;
//! a failure names its seed. Knobs (`GLUON_AUDIT_KNOBS`, `tests/audit_util`)
//! `tears`, `reorder`, `stale` and `torn-sector` are applied to the file
//! system; the others are not used here.

mod audit_util;
mod g3b_util;

use std::collections::{BTreeMap, BTreeSet};

use gluon_storage::Db;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::manifest::{Identity, VersionState};

use g3b_util::*;

const CYCLES: u32 = 4;

struct Timeline {
    log: NonceLog,
    /// The identity of the store an open acknowledged.
    acked: Option<Identity>,
    seen: BTreeMap<u64, Origin>,
}

impl Timeline {
    fn drawn(&self) -> BTreeSet<u64> {
        logged(&self.log).into_iter().collect()
    }

    /// Checks a recovered version against the timeline.
    fn check_version(&mut self, v: &VersionState, ctx: &str) {
        if let Some(a) = &self.acked {
            assert_eq!(&v.identity, a, "{ctx}: the store's identity changed");
        }
        let drawn = self.drawn();
        let (a, b) = uuid_halves(&v.identity.store_uuid);
        assert!(
            drawn.contains(&a) && drawn.contains(&b) && a != b,
            "{ctx}: store_uuid {:02x?} is not two Fs::nonce draws",
            v.identity.store_uuid
        );
        assert_eq!(
            (v.identity.origin_shard, v.identity.writer_epoch),
            (0, 0),
            "{ctx}: shard and epoch"
        );
        for (n, (_, m)) in tables(v) {
            assert_eq!(
                (m.store_uuid, m.origin_shard),
                (v.identity.store_uuid, v.identity.origin_shard),
                "{ctx}: table {n}'s uuid and shard"
            );
            assert!(
                drawn.contains(&m.nonce),
                "{ctx}: table {n}'s nonce {:#x} is no Fs::nonce draw",
                m.nonce
            );
            let first = *self.seen.entry(n).or_insert_with(|| origin(&m));
            assert_eq!(first, origin(&m), "{ctx}: table {n}'s nonce changed");
        }
    }

    /// Checks the store on `fs` as it is now (a crash image, or a live
    /// store after an acknowledged call). Returns its identity, if a store
    /// is there.
    fn check_store(&mut self, fs: &SimFs, ctx: &str) -> Option<Identity> {
        if !fs.exists(&path("CURRENT")) {
            assert!(
                self.acked.is_none(),
                "{ctx}: no CURRENT, but an open was acknowledged"
            );
            return None;
        }
        let v = recover_fs(fs).unwrap_or_else(|e| panic!("{ctx}: recover: {e}"));
        self.check_version(&v, ctx);
        let (n, _, b) = current_manifest(fs);
        let m = parse_accepted(&b).unwrap_or_else(|e| panic!("{ctx}: manifest {n}: {e}"));
        let id =
            check_identity_placement(&m).unwrap_or_else(|e| panic!("{ctx}: manifest {n}: {e}"));
        assert_eq!(id, v.identity, "{ctx}: manifest {n}'s Identity");
        Some(v.identity)
    }
}

/// One step of the workload; `Err` when the call failed.
fn step(db: &Db, rng: &mut SimRng, i: &mut u64) -> gluon_storage::Result<bool> {
    let r = rng.below(100);
    let len = if rng.chance(1, 2) { 1000 } else { 20 };
    db.put(&key(*i, len), &i.to_le_bytes())?;
    *i += 1;
    if r < 70 {
        db.flush()?;
        Ok(true)
    } else if r < 85 {
        db.compact_all()?;
        Ok(true)
    } else {
        Ok(false)
    }
}

fn run(seed: u64) {
    let mut rng = SimRng::new(seed);
    let mut fs = new_fs();
    audit_util::Knobs::from_env().apply(&fs);
    let mut t = Timeline {
        log: NonceLog::default(),
        acked: None,
        seen: BTreeMap::new(),
    };
    let mut i = 0u64;
    for cycle in 0..CYCLES {
        let ctx = format!("seed {seed} cycle {cycle}");
        let before = t.check_store(&fs, &format!("{ctx}, image"));
        // Around create (cycle 0) and reopen: cut the open sometimes.
        if rng.chance(1, 3) {
            fs.cut_power_after(rng.below(40));
        }
        match Db::open(NonceFs::over(&fs, &t.log), dir(), opts()) {
            Ok(db) => {
                let octx = format!("{ctx}, after open");
                let id = t
                    .check_store(&fs, &octx)
                    .unwrap_or_else(|| panic!("{octx}: no CURRENT"));
                if let Some(b) = before {
                    assert_eq!(id, b, "{octx}: open replaced the store's identity");
                }
                t.acked = Some(id);
                if rng.chance(3, 4) {
                    fs.cut_power_after(rng.below(600));
                }
                for s in 0..10 + rng.below(50) {
                    match step(&db, &mut rng, &mut i) {
                        Ok(true) => {
                            t.check_store(&fs, &format!("{ctx}, after step {s}"));
                        }
                        Ok(false) => {}
                        Err(e) => {
                            assert!(
                                fs.is_powered_off(),
                                "{ctx}, step {s}: failed without a power cut: {e}"
                            );
                            break;
                        }
                    }
                }
                let _ = db.close();
            }
            Err(e) => assert!(
                fs.is_powered_off(),
                "{ctx}: open failed without a power cut: {e}"
            ),
        }
        let kind = if rng.chance(1, 3) {
            CrashKind::Process
        } else {
            CrashKind::PowerLoss
        };
        fs = fs.crash(kind, &mut rng);
    }
    let ctx = format!("seed {seed} final");
    let before = t.check_store(&fs, &format!("{ctx}, image"));
    let db = Db::open(NonceFs::over(&fs, &t.log), dir(), opts())
        .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let id = t
        .check_store(&fs, &ctx)
        .expect("a store after the final open");
    if let Some(b) = before {
        assert_eq!(id, b, "{ctx}: open replaced the store's identity");
    }
    db.close().unwrap();
}

#[test]
fn identity_and_nonces_survive_crash_cycles() {
    for_each_seed("identity_and_nonces_survive_crash_cycles", 6, run);
    eprintln!("g3b_crash: knob firings: {}", audit_util::knob_firings());
}
