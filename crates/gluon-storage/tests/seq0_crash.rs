//! Slice 060 §4.3 (`the design notes`):
//! crashes around zeroing bottom compactions, on `SimFs`.
//!
//! Each seed runs several cycles on one lean store (`lean_pages`, `C` = 0,
//! synced writes, so every acknowledged op is durable and the store after
//! a crash must equal the model of every acknowledged op):
//!
//! 1. An op mix: puts and overwrites (values of 1 to 300 bytes, `FF` keys
//!    among them), deletes, range deletes, snapshots taken and released
//!    (some held across the compaction), flushes, `compact`.
//! 2. `compact_all` into the bottom (the store stays in L0 and L1, so its
//!    last step is a bottom step), with a power cut aimed by a `HookFs`
//!    hook at one of its events: a table append (mid-merge), a table sync,
//!    the store directory sync, the manifest append (before the edit) and
//!    sync, a table removal after the edit (before or while inputs are
//!    deleted). The aim is drawn from the seed; one aim in five is none.
//! 3. When the call completed: every held snapshot reads the model at its
//!    seq, and the bottom is §2.1's (stored seqs included).
//! 4. A crash: `CrashKind::PowerLoss` or `Process` (a process crash, then
//!    a power loss, one time in three), reopen; the store equals the
//!    model, stray tables are gone (the old non-zeroed inputs of an
//!    applied edit, the zeroed outputs of an unapplied one); `verify()` is
//!    clean.
//! 5. With no snapshot, a marker put and `compact_all`: every bottom entry
//!    has seq 0 and `verify()` is clean.
//! 6. WAL replay over the zeroed bottom: synced overwrites and deletes of
//!    zeroed keys (and a range delete), unflushed, a crash, reopen: the
//!    replayed versions shadow k@0.
//!
//! Background modes rotate with the seed: `Inline`, `Manual`, `Threads`.
//!
//! Red at the red commit: step 5 finds no zeroed entry (step 3's bottom
//! check too, when the cut did not fire).
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 12; more than 20 needs the
//! maintainer's approval), or `GLUON_CRASH_SEED` to replay one. Every
//! failure message names its seed, cycle and aim. Run:
//! `scripts/heavy cargo test -p gluon-storage --release --test seq0_crash`.

mod bg_util;
mod seq0_util;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bg_util::{Ev, HookFs, is_manifest, is_table};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::{Options, Snapshot};
use seq0_util::*;

const CYCLES: u64 = 3;

/// The event class a cut is aimed at, and its 0-based occurrence counted
/// from the start of the `compact_all` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Aim {
    None,
    TableAppend(u64),
    TableSync(u64),
    StoreDirSync(u64),
    ManifestAppend(u64),
    ManifestSync(u64),
    TableRemove(u64),
}

impl Aim {
    fn draw(rng: &mut SimRng) -> Aim {
        let k = rng.below(2);
        match rng.below(10) {
            0 | 1 => Aim::None,
            2 | 3 => Aim::TableAppend(rng.below(4)),
            4 => Aim::TableSync(k),
            5 => Aim::StoreDirSync(k),
            6 => Aim::ManifestAppend(k),
            7 => Aim::ManifestSync(k),
            _ => Aim::TableRemove(k),
        }
    }

    /// The class index of `ev` (0 for none of them).
    fn class(ev: &Ev<'_>) -> usize {
        match ev {
            Ev::Append { path, .. } if is_table(path) => 1,
            Ev::Sync(p) if is_table(p) => 2,
            Ev::SyncDir(d) if *d == dir() => 3,
            Ev::Append { path, .. } if is_manifest(path) => 4,
            Ev::Sync(p) if is_manifest(p) => 5,
            Ev::Remove(p) if is_table(p) => 6,
            _ => 0,
        }
    }

    fn target(self) -> Option<(usize, u64)> {
        match self {
            Aim::None => None,
            Aim::TableAppend(k) => Some((1, k)),
            Aim::TableSync(k) => Some((2, k)),
            Aim::StoreDirSync(k) => Some((3, k)),
            Aim::ManifestAppend(k) => Some((4, k)),
            Aim::ManifestSync(k) => Some((5, k)),
            Aim::TableRemove(k) => Some((6, k)),
        }
    }
}

fn mode_of(seed: u64) -> Background {
    match seed % 3 {
        0 => Background::Inline,
        1 => Background::Manual,
        _ => Background::Threads,
    }
}

fn crash_opts(seed: u64) -> Options {
    let mut o = opts(true);
    o.sync_writes = true;
    o.background = mode_of(seed);
    o.table_bytes = 32 << 10;
    o
}

struct Run {
    seed: u64,
    rng: SimRng,
    s: Store,
    hook: Arc<HookFs>,
    cycle: u64,
    aim: Aim,
    keys: Vec<Vec<u8>>,
    /// Cuts that fired, by aim class (index 0: the call completed).
    fired: [u64; 7],
}

impl Run {
    fn new(seed: u64) -> Run {
        let sim = SimFs::new();
        let hook = HookFs::over(&sim);
        let fs: Arc<dyn Fs> = hook.clone();
        let s = Store::with_fs(sim, fs, crash_opts(seed), &format!("seed {seed}"));
        let mut keys: Vec<Vec<u8>> = (0..90).map(key).collect();
        keys.extend([vec![0xFF], vec![0xFF; 9], vec![0xFF; 300], vec![0x00]]);
        Run {
            seed,
            rng: SimRng::new(0x060_C4A5 ^ seed.wrapping_mul(0x9E37_79B9)),
            s,
            hook,
            cycle: 0,
            aim: Aim::None,
            keys,
            fired: [0; 7],
        }
    }

    fn ctx(&self) -> String {
        format!(
            "seed {} ({:?}) cycle {} aim {:?}",
            self.seed,
            mode_of(self.seed),
            self.cycle,
            self.aim
        )
    }

    fn set_ctx(&mut self, what: &str) {
        self.s.ctx = format!("{}: {what}", self.ctx());
    }

    fn pick(&mut self) -> Vec<u8> {
        let i = self.rng.below(self.keys.len() as u64) as usize;
        self.keys[i].clone()
    }

    /// `n` random ops; returns the snapshots it took and still holds.
    fn ops(&mut self, n: u64) -> Vec<Snapshot> {
        let mut snaps: Vec<Snapshot> = Vec::new();
        for _ in 0..n {
            match self.rng.below(40) {
                0..=23 => {
                    let k = self.pick();
                    let len = 1 + self.rng.below(300) as usize;
                    let tag = self.s.m.last + 1;
                    self.s.put(&k, &val(&k, tag, len));
                }
                24..=30 => {
                    let k = self.pick();
                    self.s.del(&k);
                }
                31 | 32 => {
                    let a = self.rng.below(90);
                    let b = a + 1 + self.rng.below(8);
                    self.s.range(&key(a), Some(&key(b)));
                }
                33..=35 => snaps.push(self.s.db().snapshot()),
                36 if !snaps.is_empty() => {
                    let i = self.rng.below(snaps.len() as u64) as usize;
                    snaps.swap_remove(i);
                }
                37 => self.s.flush(),
                38 => {
                    self.s.flush();
                    self.s.compact();
                }
                _ => {}
            }
        }
        snaps
    }

    /// `compact_all` with the cut aimed at `self.aim`; returns whether the
    /// call completed (the cut did not fire).
    fn compact_all_aimed(&mut self) -> bool {
        let target = self.aim.target();
        let fired = Arc::new(AtomicBool::new(false));
        let counts: Arc<[AtomicU64; 7]> = Arc::new(Default::default());
        {
            let (fired, counts, sim) =
                (Arc::clone(&fired), Arc::clone(&counts), self.s.sim.clone());
            self.hook.set_hook(move |ev| {
                if fired.load(Ordering::SeqCst) {
                    return Ok(());
                }
                let c = Aim::class(ev);
                if c == 0 {
                    return Ok(());
                }
                let seen = counts[c].fetch_add(1, Ordering::SeqCst);
                if target == Some((c, seen)) {
                    fired.store(true, Ordering::SeqCst);
                    sim.cut_power();
                }
                Ok(())
            });
        }
        let r = self.s.db().compact_all();
        self.hook.clear_hook();
        let fired = fired.load(Ordering::SeqCst);
        if !fired {
            r.unwrap_or_else(|e| panic!("{}: compact_all with no cut: {e}", self.ctx()));
        }
        !fired
    }

    /// A crash of a kind drawn from the seed, then reopen; the store must
    /// equal the model.
    fn crash_and_reopen(&mut self, what: &str) {
        let image = match self.rng.below(3) {
            0 => self.s.sim.crash(CrashKind::PowerLoss, &mut self.rng),
            1 => self.s.sim.crash(CrashKind::Process, &mut self.rng),
            _ => self
                .s
                .sim
                .crash(CrashKind::Process, &mut self.rng)
                .crash(CrashKind::PowerLoss, &mut self.rng),
        };
        self.s.drop_db();
        self.hook = HookFs::over(&image);
        self.s.sim = image;
        self.s.fs = self.hook.clone();
        self.set_ctx(what);
        self.s.open_again();
        self.s.check_reads(&[], &[], "after reopen");
        if mode_of(self.seed) != Background::Threads {
            let listed: Vec<u64> = {
                let mut v: Vec<u64> = self.s.tables().iter().map(|t| t.meta.number).collect();
                v.sort();
                v
            };
            let mut files: Vec<u64> = self
                .s
                .fs
                .list(dir())
                .unwrap_or_default()
                .into_iter()
                .filter_map(|n| {
                    n.strip_suffix(".gtb")
                        .and_then(|h| u64::from_str_radix(h, 16).ok())
                })
                .collect();
            files.sort();
            assert_eq!(
                files, listed,
                "{}: table files after reopen are not the manifest's",
                self.s.ctx
            );
        }
    }

    fn cycle(&mut self) {
        self.aim = Aim::None;
        self.set_ctx("ops");
        let n = 60 + self.rng.below(120);
        let snaps = self.ops(n);
        // Keep the data in L0 and L1: `compact_all`'s last step is the
        // bottom step.
        let refs: Vec<&Snapshot> = snaps.iter().collect();
        self.s.check_reads(&refs, &[], "before compact_all");
        self.aim = Aim::draw(&mut self.rng);
        self.set_ctx("compact_all");
        let oldest = snaps.iter().map(|x| x.seq()).min().unwrap_or(self.s.m.last);
        let completed = self.compact_all_aimed();
        self.fired[if completed {
            0
        } else {
            self.aim.target().map_or(0, |t| t.0)
        }] += 1;
        if completed {
            self.s
                .check_reads(&refs, &[], "snapshot reads after compact_all");
            let ts = self.s.bottom();
            assert!(
                self.s.tables().iter().all(|t| t.level == ts[0].level),
                "{}: data above the bottom after compact_all",
                self.s.ctx
            );
            let want = expected_bottom(&self.s.m, oldest, true);
            assert_bottom(
                &all_entries(&ts),
                &want,
                &format!("{}: the bottom", self.s.ctx),
            );
        }
        drop(refs);
        drop(snaps);
        self.crash_and_reopen(if completed {
            "crash after compact_all"
        } else {
            "crash at the aim"
        });

        // Every bottom entry zeroed by a marker put and `compact_all`.
        self.aim = Aim::None;
        self.set_ctx("marker compact_all");
        self.s.put(b"marker", &self.s.m.last.to_le_bytes());
        self.s.compact_all();
        let ts = self.s.bottom();
        assert_all_zero(&ts, &self.s.ctx);
        let want = expected_bottom(&self.s.m, self.s.m.last, true);
        assert_bottom(&all_entries(&ts), &want, &self.s.ctx);
        self.s.check_reads(&[], &[], "after the marker compact_all");

        // WAL replay over the zeroed bottom.
        self.set_ctx("WAL replay over a zeroed bottom");
        for _ in 0..20 {
            let k = self.pick();
            if self.rng.chance(1, 4) {
                self.s.del(&k);
            } else {
                let tag = self.s.m.last + 1;
                self.s
                    .put(&k, &val(&k, tag, 1 + self.rng.below(100) as usize));
            }
        }
        let a = self.rng.below(90);
        self.s.range(&key(a), Some(&key(a + 3)));
        self.crash_and_reopen("WAL replay over a zeroed bottom");
    }

    fn run(mut self) -> [u64; 7] {
        for c in 0..CYCLES {
            self.cycle = c;
            self.cycle();
        }
        self.fired
    }
}

#[test]
fn seq0_crash_cycles() {
    let seeds = seeds("GLUON_CRASH_SEEDS", "GLUON_CRASH_SEED", 12);
    let mut fired = [0u64; 7];
    for &seed in &seeds {
        for (t, f) in fired.iter_mut().zip(Run::new(seed).run()) {
            *t += f;
        }
    }
    println!(
        "compact_all calls: {} completed; cuts fired at table append {}, table sync {}, store dir \
         sync {}, manifest append {}, manifest sync {}, table remove {}",
        fired[0], fired[1], fired[2], fired[3], fired[4], fired[5], fired[6]
    );
    if seeds.len() >= 12 {
        assert!(
            fired[0] > 0,
            "test bug: no compact_all completed: {fired:?}"
        );
        assert!(
            fired[1..].iter().filter(|&&f| f > 0).count() >= 4,
            "test bug: cuts fired in fewer than 4 aim classes: {fired:?}"
        );
    }
}
