//! Slice RD-1 (`the design notes`):
//! power cuts inside the two steps a refused compaction runs instead of
//! itself: a table cut in its own level (`compaction::split_in_place`), and
//! a table moved one level down out of L0's way (`relief_picks`).
//!
//! **The store** ([`base`]): L2 holds more small range deletes than one
//! compaction can, over live, deleted and overwritten keys. L1 holds a table
//! of wide range deletes, overwrites and point deletes over all of that, and
//! 400 small deletes beside it. [`Writes`] adds two L0 tables, a full
//! memtable and a few writes in the next one, under a snapshot, every write
//! synced. Once the full one is flushed, L0 is due for a compaction that does
//! not fit. So L1's wide table must go first, and it does not fit beside L2
//! either: it is cut.
//!
//! **The steps** ([`reference`]): a run without a cut, in `Manual` mode, so
//! that every run does the same file-system operations. A hook reads the
//! manifest after each of its syncs and names the step by what the edit
//! moved ([`Kind`]). The run must hold both steps, the cut must part a range
//! delete that hides older keys on both sides, and reads must be right
//! afterwards, at the snapshot too.
//!
//! **The cuts:** at every operation of the first step of each kind, and at
//! one seeded operation of every other step. Each cut takes two images:
//! - a power loss (for some cuts a process crash): the store opens, reads as
//!   the model, verifies, holds no file it should have removed, and a
//!   `compact_all` leaves no range delete. Some are first cut again, anywhere
//!   in that `compact_all`;
//! - a power loss after which the manifest is gone too: `repair` rebuilds the
//!   store, loses nothing, and no deleted or overwritten value is back.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 5, 1 in debug builds), `GLUON_CRASH_SEED=n` replays one.
//! A failure names its seed and its cut.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_split_crash`.

mod bg_util;
mod rdel_e2e_util;
mod rdel_gc_util;
mod rdel_util;

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard};

use bg_util::{Ev, HookFs, is_manifest, is_table};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::manifest::TableMeta;
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Db, Options};
use rdel_e2e_util::disk::{self, Frag};
use rdel_e2e_util::{Model, Op, Pairs, batch, dir, dynfs, env_seeds, open_ok, show, small, write};
use rdel_gc_util::{dkey, no_fragments, shuffled};

const DEFAULT_SEEDS: u64 = 5;
/// Indexes `0..DEEP` have a small delete each in L2, `DEEP..ALL` in L1.
const DEEP: u64 = 1_500;
const ALL: u64 = DEEP + 400;
/// The small deletes that fill a memtable under the snapshot. A compaction
/// cannot hold them beside L1's, and must hold them alone: L0 is never done in
/// parts. Alone they take their list up to three times over once nothing keeps
/// them (the merge, its droppable ones dropped, neighbours joined).
const TOP: usize = 150;
/// The bounds of a small delete: a compaction holds about 500 of them.
const BOUND: usize = 1_000;
/// Above every key of the model.
const MARKER: &[u8] = b"zz-marker";

// ───────────────────────────── the store ─────────────────────────────

fn bound(i: u64, c: u8) -> Vec<u8> {
    let mut k = dkey(i, c);
    k.resize(BOUND, c);
    k
}

/// The small delete `[bound(i, c), bound(i, c + 1))`.
fn small_delete(i: u64, c: u8) -> Op {
    Op::Range(bound(i, c), Some(bound(i, c + 1)))
}

/// A key under `small_delete(i, c)`.
fn under(i: u64, c: u8) -> Vec<u8> {
    let mut k = dkey(i, c);
    k.push(c + 1);
    k
}

/// A key of index `i` under no small delete.
fn beside(i: u64) -> Vec<u8> {
    dkey(i, b'x')
}

/// A delete of everything of indexes `from..to`.
fn wide(from: u64, to: u64) -> Op {
    Op::Range(dkey(from, b'A'), Some(dkey(to, b'A')))
}

/// Overwrites and point deletes among indexes `0..n`, wide deletes among
/// `0..DEEP`, away from L0's small ones ([`TOP`]).
fn mixed(rng: &mut SimRng, n: u64, (puts, dels, wides): (u64, u64, u64), tag: &str) -> Vec<Op> {
    let mut left = [puts, dels, wides];
    let mut ops = Vec::new();
    while left.iter().sum::<u64>() > 0 {
        let k = rng.below(3) as usize;
        if left[k] == 0 {
            continue;
        }
        left[k] -= 1;
        let i = rng.below(if k == 2 { DEEP } else { n });
        let key = match rng.below(3) {
            0 => under(i, b'a'),
            _ => beside(i),
        };
        ops.push(match k {
            0 => Op::Put(key, format!("{tag}-{}", ops.len()).into_bytes()),
            1 => Op::Del(key),
            _ => wide(i, (i + 5 + rng.below(100)).min(DEEP)),
        });
    }
    ops
}

/// A compaction holds what the background share has free, about 1.5 MiB.
fn opts(mode: Background) -> Options {
    let mut o = small(mode);
    o.memtable_bytes = 8 << 20;
    o.memtable_range_del_bytes = 256 << 10;
    o.table_range_del_bytes = 64 << 10;
    o.table_bytes = 256 << 10;
    o.wal_segment_bytes = 8 << 20;
    o.l0_compaction_trigger = 3;
    o.l0_stop_trigger = 6;
    // The triggers never move L1 down.
    o.level_base_bytes = 1 << 40;
    o.metadata_limit = Some(1);
    o
}

/// Room for a repair, which holds every range delete at once.
fn roomy() -> Options {
    let mut o = opts(Background::Manual);
    o.memtable_bytes = 128 << 20;
    o.memtable_range_del_bytes = 16 << 20;
    o.memory_budget = 1 << 30;
    o.metadata_limit = None;
    o
}

/// L1 and L2, closed.
fn base(seed: u64) -> (SimFs, Model) {
    let ctx = format!("seed {seed}: fixture");
    let mut rng = SimRng::new(seed ^ 0x5D1_C8A5);
    let fs = SimFs::new();
    let mut o = opts(Background::Inline);
    o.memtable_range_del_bytes = 128 << 10;
    let db = open_ok(&fs, &o, &ctx);
    let mut m = Model::default();
    let mut ops = Vec::new();
    for i in 0..ALL {
        let put = |k: Vec<u8>| Op::Put(k, format!("old-{i}").into_bytes());
        ops.push(put(beside(i)));
        if i % 3 == 0 {
            ops.extend([put(under(i, b'a')), put(under(i, b'd'))]);
        }
    }
    write(&db, &mut m, &ops, false, &ctx);
    let snap = db.snapshot();
    for i in shuffled(DEEP, seed) {
        write(&db, &mut m, &[small_delete(i, b'a')], false, &ctx);
    }
    db.compact_all().unwrap();
    drop(snap);

    let _snap = db.snapshot();
    // Gaps, as a compaction does not read a table of L2 (about 32 indexes)
    // that lies under these deletes whole, and must not fit.
    let mut ops: Vec<Op> = (0..DEEP / 36).map(|j| wide(36 * j, 36 * j + 33)).collect();
    ops.extend(mixed(&mut rng, DEEP, (80, 40, 2), "l1"));
    write(&db, &mut m, &ops, false, &ctx);
    for i in shuffled(ALL - DEEP, seed) {
        write(&db, &mut m, &[small_delete(DEEP + i, b'a')], false, &ctx);
    }
    db.compact().unwrap();
    let t = db.shape().tables;
    assert!(
        t.len() == 3 && t[0] == 0 && t[1] > 10 && t[2] > 40,
        "{ctx}: tables {t:?}"
    );
    db.close().unwrap();
    (fs, m)
}

/// What each run writes under its snapshot, a batch each: two L0 tables, two
/// halves of a memtable's fill, and what follows in the next memtable.
struct Writes([Vec<Op>; 5]);

impl Writes {
    fn new(seed: u64) -> Writes {
        let mut rng = SimRng::new(seed ^ 0x5D1_0070);
        let ids = shuffled(ALL - DEEP, seed + 1);
        let fill = |ids: &[u64]| ids.iter().map(|i| small_delete(DEEP + i, b'd')).collect();
        Writes([
            mixed(&mut rng, ALL, (40, 20, 5), "l0a"),
            mixed(&mut rng, ALL, (40, 20, 5), "l0b"),
            fill(&ids[..TOP / 2]),
            fill(&ids[TOP / 2..TOP]),
            mixed(&mut rng, ALL, (12, 6, 2), "wal"),
        ])
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Driver {
    CompactAll,
    Background,
}

impl Driver {
    fn drive(self, db: &Db) -> gluon_storage::Result<()> {
        match self {
            Driver::CompactAll => db.compact_all(),
            Driver::Background => {
                while db.run_background_once()? {}
                Ok(())
            }
        }
    }
}

/// Opens `fs`, writes `w` under a snapshot, runs the driver, then `after`.
/// `ready` sees the store just before the driver.
fn run(
    fs: Arc<dyn Fs>,
    w: &Writes,
    driver: Driver,
    ctx: &str,
    mut ready: impl FnMut(&Db),
    after: impl FnOnce(&Db, &gluon_storage::Snapshot),
) -> gluon_storage::Result<()> {
    let db = Db::open(fs, dir(), opts(Background::Manual))
        .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let snap = db.snapshot();
    for (j, ops) in w.0.iter().enumerate() {
        db.write(&batch(ops), true)
            .unwrap_or_else(|e| panic!("{ctx}: write: {e}"));
        if j < 2 {
            db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        }
    }
    let s = db.shape();
    assert!(s.tables[0] == 2 && s.imms == 1, "{ctx}: fixture: {s:?}");
    ready(&db);
    driver.drive(&db)?;
    after(&db, &snap);
    Ok(())
}

// ───────────────────────────── the steps ─────────────────────────────

/// What a manifest edit did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// One table replaced by several of its own level, with data below.
    Split,
    /// A table of L1 or deeper moved down with L0's compaction waiting.
    Relief,
    /// A table of the deepest level rewritten there.
    Bottom,
    Other,
}

#[derive(Debug, Clone)]
struct Step {
    kind: Kind,
    /// The mutating operations of the step, by their number.
    ops: std::ops::Range<u64>,
    added: BTreeSet<u64>,
    /// The range deletes a `Split` parted: each with the cut.
    parted: Vec<(Frag, Vec<u8>)>,
}

type Levels = Vec<Vec<TableMeta>>;

fn numbers(l: &Levels, level: usize) -> BTreeSet<u64> {
    let tables = l.get(level).into_iter().flatten();
    tables.map(|t| t.number).collect()
}

/// The steps of a run, from its file-system events.
#[derive(Default)]
struct Watch {
    levels: Levels,
    start: Option<u64>,
    /// The manifest was synced, and not read since.
    edited: bool,
    steps: Vec<Step>,
}

impl Watch {
    fn see(&mut self, sim: &SimFs, ev: Option<&Ev<'_>>) {
        let now = sim.mutating_ops();
        if std::mem::take(&mut self.edited) {
            let levels = disk::manifest(sim).levels;
            if levels != self.levels {
                self.step(sim, levels);
            }
        }
        // A step starts with its first table, or, if it writes none, with its
        // edit.
        let starts = match ev {
            Some(Ev::Create(p)) => is_table(p),
            Some(Ev::Append { path, .. }) => is_manifest(path),
            _ => false,
        };
        if starts && self.start.is_none() {
            self.close(now);
            self.start = Some(now);
        }
        match ev {
            Some(Ev::Sync(p)) if is_manifest(p) => self.edited = true,
            None => self.close(now),
            _ => {}
        }
    }

    /// The last step ends where the next one starts.
    fn close(&mut self, now: u64) {
        if let Some(s) = self.steps.last_mut()
            && s.ops.end == u64::MAX
        {
            s.ops.end = now;
        }
    }

    fn step(&mut self, sim: &SimFs, new: Levels) {
        let old = std::mem::replace(&mut self.levels, new);
        let new = &self.levels;
        let depth = old.len().max(new.len());
        let gone = |l| &numbers(&old, l) - &numbers(new, l);
        let come = |l| &numbers(new, l) - &numbers(&old, l);
        let from: Vec<usize> = (0..depth).filter(|&l| !gone(l).is_empty()).collect();
        let to: Vec<usize> = (0..depth).filter(|&l| !come(l).is_empty()).collect();
        let below = |l: usize| old.iter().skip(l + 1).any(|t| !t.is_empty());
        let kind = match (from.as_slice(), to.as_slice()) {
            (&[a], &[b]) if a == b && gone(a).len() == 1 => match below(a) {
                true if come(a).len() >= 2 => Kind::Split,
                true => Kind::Other,
                false => Kind::Bottom,
            },
            (&[a, ..], _) if a > 0 && gone(a).len() == 1 && old[0].len() >= 2 => Kind::Relief,
            _ => Kind::Other,
        };
        let added = (0..depth).flat_map(come).collect();
        let mut parted = Vec::new();
        if kind == Kind::Split {
            let l = from[0];
            let table = old[l].iter().find(|t| gone(l).contains(&t.number)).unwrap();
            let out = come(l);
            let starts = new[l].iter().filter(|t| out.contains(&t.number)).skip(1);
            assert!(
                sim.exists(&disk::table_path(table.number)),
                "table {} was deleted before the edit that replaces it was synced",
                table.number
            );
            let frags = disk::table_frags(sim, table);
            for t in starts {
                let c = &t.smallest;
                let cut = frags
                    .iter()
                    .find(|f| f.start < *c && f.end.as_ref().is_none_or(|e| c < e));
                parted.extend(cut.map(|f| (f.clone(), c.clone())));
            }
        }
        self.steps.push(Step {
            kind,
            ops: self.start.take().expect("an edit is appended")..u64::MAX,
            added,
            parted,
        });
    }
}

struct Reference {
    /// The operations a fork of the base counts before it is opened.
    from: u64,
    steps: Vec<Step>,
    /// Keys to `get`: some of all, and hidden ones on both sides of each cut.
    probes: Vec<Vec<u8>>,
}

fn lock(w: &Mutex<Watch>) -> MutexGuard<'_, Watch> {
    w.lock().unwrap_or_else(|e| e.into_inner())
}

/// A key of `[lo, hi)` that a range delete hides, an older value below it.
fn hidden(m: &Model, lo: &[u8], hi: Option<&[u8]>) -> Option<Vec<u8>> {
    let mut inside = m
        .keys()
        .filter(|k| k.as_slice() >= lo && hi.is_none_or(|h| k.as_slice() < h));
    inside
        .find(|k| {
            let old = m.point(k, m.last).filter(|(_, v)| v.is_some());
            old.is_some_and(|(seq, _)| m.cover(k, m.last) > seq)
        })
        .cloned()
}

fn reference(
    fs: &SimFs,
    m: &Model,
    at_snap: u64,
    w: &Writes,
    driver: Driver,
    ctx: &str,
) -> Reference {
    let ctx = &format!("{ctx}, no cut");
    let sim = fs.fork();
    let from = sim.mutating_ops();
    let hooked = HookFs::over(&sim);
    let watch = Arc::new(Mutex::new(Watch::default()));
    let mut refused = 0;
    run(
        hooked.clone(),
        w,
        driver,
        ctx,
        |_| {
            lock(&watch).levels = disk::manifest(&sim).levels;
            let (w, s) = (Arc::clone(&watch), sim.clone());
            hooked.set_hook(move |ev| {
                lock(&w).see(&s, Some(ev));
                Ok(())
            });
        },
        |db, snap| {
            hooked.clear_hook();
            lock(&watch).see(&sim, None);
            refused = db.memory_usage().carry_refusals;
            assert_eq!(snap.seq(), at_snap, "{ctx}: fixture: the snapshot");
            let got = db.scan_at(snap, b"", None, usize::MAX).unwrap();
            same(&got, &m.live(at_snap), &format!("{ctx}: at the snapshot"));
            same(&scan(db, ctx), &m.live(m.last), ctx);
            assert_eq!(db.shape().tables[0], 0, "{ctx}: L0 was compacted");
        },
    )
    .unwrap_or_else(|e| panic!("{ctx}: {e}"));

    let steps = std::mem::take(&mut lock(&watch).steps);
    let count = |k: Kind| steps.iter().filter(|s| s.kind == k).count();
    eprintln!(
        "{ctx}: {refused} carries refused; {} steps: {} cut in place, {} moved for L0, {} \
         rewritten at the bottom",
        steps.len(),
        count(Kind::Split),
        count(Kind::Relief),
        count(Kind::Bottom)
    );
    assert!(refused > 0, "{ctx}: fixture: no carry was refused");
    assert!(count(Kind::Split) > 0, "{ctx}: fixture: no table was cut");
    assert!(
        count(Kind::Relief) > 0,
        "{ctx}: fixture: no table was moved"
    );
    let mut probes: Vec<Vec<u8>> = m.keys().step_by(41).cloned().collect();
    let mut both = 0;
    for (f, c) in steps.iter().flat_map(|s| &s.parted) {
        let left = hidden(m, &f.start, Some(c));
        let right = hidden(m, c, f.end.as_deref());
        both += usize::from(left.is_some() && right.is_some());
        probes.extend(left.into_iter().chain(right));
    }
    assert!(
        both > 0,
        "{ctx}: fixture: no parted delete hides keys on both sides"
    );
    Reference {
        from,
        steps,
        probes,
    }
}

// ───────────────────────────── the checks ─────────────────────────────

fn scan(db: &Db, ctx: &str) -> Pairs {
    db.scan(b"", Some(MARKER), usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"))
}

fn same(got: &Pairs, want: &Pairs, ctx: &str) {
    if got != want {
        let d = got.iter().zip(want).find(|(g, w)| g != w);
        panic!(
            "{ctx}: {} pairs, {} in the model; first difference (got, want): {:?}",
            got.len(),
            want.len(),
            d.map(|(g, w)| [g, w].map(|(k, v)| (show(k), show(v))))
        );
    }
}

struct Case<'a> {
    m: &'a Model,
    /// The model's pairs now.
    live: Pairs,
    r: &'a Reference,
}

impl Case<'_> {
    fn reads(&self, db: &Db, ctx: &str) {
        same(&scan(db, ctx), &self.live, ctx);
        for k in &self.r.probes {
            let got = db
                .get(k)
                .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
            assert_eq!(got, self.m.get(k, self.m.last), "{ctx}: get {}", show(k));
        }
    }

    /// The store reads right and is sound, and a `compact_all` ends with no
    /// range delete left.
    fn sound(&self, db: &Db, fs: &SimFs, ctx: &str) {
        self.reads(db, ctx);
        let v = db.verify().unwrap_or_else(|e| panic!("{ctx}: verify: {e}"));
        assert!(v.is_clean(), "{ctx}: {:?}", v.problems);
        no_leftovers(fs, ctx);
        // A store in one level is left as it is (`Db::compact_all`): a write
        // makes it merge again.
        db.put(MARKER, b"v").unwrap();
        db.compact_all()
            .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}; {:?}", db.shape()));
        let ctx = format!("{ctx}, compacted");
        no_fragments(db, &ctx);
        self.reads(db, &ctx);
        no_leftovers(fs, &ctx);
    }

    /// `img` after a crash. `step`: the one it struck, whose outputs are all
    /// that may be in `lost/`.
    fn recovers(&self, img: &SimFs, step: Option<&Step>, ctx: &str) {
        let db = open_ok(img, &opts(Background::Manual), ctx);
        if let Some(s) = step {
            let ours: BTreeSet<String> = s.added.iter().map(|&n| table_name(n)).collect();
            let lost: BTreeSet<String> = db.lost_files().into_iter().collect();
            assert!(
                lost.is_subset(&ours),
                "{ctx}: {lost:?} in lost/, the step wrote {ours:?}"
            );
        }
        self.sound(&db, img, ctx);
        db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    }

    /// Cuts the power again, in a `compact_all` of `img` under a snapshot.
    fn cut_again(&self, img: &SimFs, rng: &mut SimRng, ctx: &str) {
        let mut at = 0;
        for cut in [false, true] {
            let sim = img.fork();
            let db = open_ok(&sim, &opts(Background::Manual), ctx);
            let _snap = db.snapshot();
            let before = sim.mutating_ops();
            if cut {
                sim.cut_power_after(at);
            }
            let r = db.compact_all();
            if !cut {
                r.unwrap_or_else(|e| panic!("{ctx}: compact_all under a snapshot: {e}"));
                let ops = sim.mutating_ops() - before;
                if ops == 0 {
                    // The first cut came after the last edit: the store is
                    // in one level, which `compact_all` leaves as it is.
                    return;
                }
                at = rng.below(ops);
                continue;
            }
            assert!(r.is_err(), "{ctx}: test bug: the second cut never came");
            drop(db);
            let ctx = format!("{ctx}, cut again {at} operations into the next compact_all");
            self.recovers(&sim.crash(CrashKind::PowerLoss, rng), None, &ctx);
        }
    }

    /// The manifest is lost with the power: `repair` rebuilds the store.
    fn repairs(&self, img: &SimFs, ctx: &str) {
        for n in img.list(dir()).unwrap() {
            if n == "CURRENT" || n.starts_with("MANIFEST-") {
                img.remove(&dir().join(n)).unwrap();
            }
        }
        img.sync_dir(dir()).unwrap();
        let o = roomy();
        let r = repair(dynfs(img), dir(), &RepairOptions::new(o.clone()))
            .unwrap_or_else(|e| panic!("{ctx}: repair: {e}"));
        assert!(
            r.manifest_rebuilt && !r.lost() && r.left_out.is_empty(),
            "{ctx}: {r:?}"
        );
        let db = open_ok(img, &o, ctx);
        self.sound(&db, img, ctx);
        db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    }
}

fn table_name(n: u64) -> String {
    let p = disk::table_path(n);
    p.file_name().unwrap().to_str().unwrap().to_owned()
}

/// The directory holds the manifest's tables, one manifest, and no file of
/// an unfinished step.
fn no_leftovers(fs: &SimFs, ctx: &str) {
    let names = fs.list(dir()).unwrap();
    let tables: BTreeSet<String> = names
        .iter()
        .filter(|n| is_table(Path::new(n)))
        .cloned()
        .collect();
    let live = disk::tables(fs)
        .iter()
        .map(|(_, t)| table_name(t.number))
        .collect();
    assert_eq!(
        tables, live,
        "{ctx}: the tables on disk, and the manifest's"
    );
    let manifests = names.iter().filter(|n| n.starts_with("MANIFEST-")).count();
    let tmp = names.iter().any(|n| n.ends_with(".tmp"));
    assert!(manifests == 1 && !tmp, "{ctx}: {names:?}");
}

// ───────────────────────────── the cuts ─────────────────────────────

/// Every operation of the first step of each kind, one of each other step.
fn cuts<'a>(steps: &'a [Step], rng: &mut SimRng) -> Vec<(&'a Step, u64)> {
    let mut whole = Vec::new();
    let mut out = Vec::new();
    for s in steps {
        if s.kind != Kind::Other && !whole.contains(&s.kind) {
            whole.push(s.kind);
            out.extend(s.ops.clone().map(|k| (s, k)));
        } else {
            out.push((s, s.ops.start + rng.below(s.ops.end - s.ops.start)));
        }
    }
    out
}

fn case(driver: Driver) {
    for seed in env_seeds("GLUON_CRASH_SEEDS", "GLUON_CRASH_SEED", DEFAULT_SEEDS) {
        let name = format!("{driver:?}, seed {seed} (GLUON_CRASH_SEED={seed})");
        let mut rng = SimRng::new(seed ^ 0x5D1_CC75);
        let (fs, mut m) = base(seed);
        let w = Writes::new(seed);
        let at_snap = m.last;
        for ops in &w.0 {
            m.apply_batch(ops, m.last + ops.len() as u64);
        }
        let r = reference(&fs, &m, at_snap, &w, driver, &name);
        let c = Case {
            m: &m,
            live: m.live(m.last),
            r: &r,
        };
        let cuts = cuts(&r.steps, &mut rng);
        eprintln!("{name}: {} cuts", cuts.len());
        for (n, &(step, k)) in cuts.iter().enumerate() {
            let ctx = format!(
                "{name}, cut at operation {} of {} of a {:?} step",
                k - step.ops.start,
                step.ops.end - step.ops.start,
                step.kind
            );
            let sim = fs.fork();
            sim.cut_power_after(k - r.from);
            let res = run(dynfs(&sim), &w, driver, &ctx, |_| {}, |_, _| {});
            assert!(
                res.is_err() && sim.is_powered_off() && sim.mutating_ops() == k,
                "{ctx}: test bug: the cut never came: {res:?}"
            );
            let kind = if n % 5 == 4 {
                CrashKind::Process
            } else {
                CrashKind::PowerLoss
            };
            let img = sim.crash(kind, &mut rng);
            let lost = sim.crash(CrashKind::PowerLoss, &mut rng);
            let again = (n % 8 == 7).then(|| img.fork());
            c.recovers(&img, Some(step), &format!("{ctx}, {kind:?}"));
            if let Some(img) = again {
                c.cut_again(&img, &mut rng, &format!("{ctx}, {kind:?}"));
            }
            c.repairs(&lost, &format!("{ctx}, PowerLoss, the manifest lost"));
        }
    }
}

#[test]
fn cuts_in_a_compact_all() {
    case(Driver::CompactAll);
}

#[test]
fn cuts_in_background_steps() {
    case(Driver::Background);
}
