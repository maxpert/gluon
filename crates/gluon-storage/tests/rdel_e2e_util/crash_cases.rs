//! The range-delete cases of the crash suites, one function per suite,
//! each run by a `#[test]` in that suite's file over [`super::crash`]'s
//! harness.
//!
//! | Suite | Function |
//! |---|---|
//! | `crash` | [`random_mix`] |
//! | `bg_crash` | [`cut_inside_flush_and_compaction`] |
//! | `compact_all_crash` | [`compact_all_carry`] |
//! | `flush_drop_crash` | [`snapshot_across_range_delete`] |
//! | `entry_cache_crash` | [`hot_cache_then_range_delete`] |
//! | `g3c_crash` | [`entry_free_table_cuts`], [`tombstone_only_table_holds_last_seq`] |
//! | `manifest_roll_crash` | [`roll_with_tag8_tables`] |
//! | `table_cache_crash` | [`evicted_lists_under_an_iterator`] |
//! | `iter_crash` | [`iterators_across_carrying_compactions`] |
//! | `wal_crash` | [`op3_records_torn_or_damaged`] |
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 20), `GLUON_CRASH_SEED=n` replays
//! one. A failure names the case, the seed, the cycle and the step.

#![allow(dead_code)]

use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};

use gluon_storage::{Db, DbIter, IterOptions, Options};

use super::check::{self, At, Cursor, MPos, Step as IStep};
use super::crash::{Case, Track, View, run_seeds, seeds};
use super::model::{Model, Op, show};
use super::{disk, open, small};

const DEFAULT_SEEDS: u64 = 20;

fn key(rng: &mut SimRng) -> Vec<u8> {
    format!("k{:03}", rng.below(200)).into_bytes()
}

fn value(rng: &mut SimRng, tag: u64) -> Vec<u8> {
    let mut v = format!("v{tag}-").into_bytes();
    v.resize(8 + rng.below(120) as usize, b'.');
    v
}

/// A random range op over `k000..k199`: bounded, single-key, from the
/// empty key, or unbounded.
fn range_op(rng: &mut SimRng) -> Op {
    let a = rng.below(200);
    let b = a + 1 + rng.below(40);
    let s = format!("k{a:03}").into_bytes();
    match rng.below(10) {
        0 => Op::Range(s, None),
        1 => Op::Range(
            Vec::new(),
            Some(format!("k{:03}", rng.below(30)).into_bytes()),
        ),
        2 => {
            let mut e = s.clone();
            e.push(0);
            Op::Range(s, Some(e))
        }
        _ => Op::Range(s, Some(format!("k{b:03}").into_bytes())),
    }
}

/// A batch of 1 to 4 ops, `range_pct` percent of them range deletes.
fn batch(rng: &mut SimRng, range_pct: u64, tag: u64) -> Vec<Op> {
    (0..1 + rng.below(4))
        .map(|i| {
            let r = rng.below(100);
            if r < range_pct {
                range_op(rng)
            } else if r < range_pct + 15 {
                Op::Del(key(rng))
            } else {
                Op::Put(key(rng), value(rng, tag * 8 + i))
            }
        })
        .collect()
}

/// One write of a random batch, synced one time in ten.
fn write_some(
    db: &Db,
    t: &mut Track,
    rng: &mut SimRng,
    range_pct: u64,
    i: u64,
) -> gluon_storage::Result<()> {
    let b = batch(rng, range_pct, i);
    t.write(db, &b, rng.chance(1, 10)).map(|_| ())
}

/// The aimed op of a cycle: arms the cut (if this cycle's plan is aimed)
/// within `window` mutating ops, runs `op`, and notes where it landed.
fn aimed<T>(
    fs: &SimFs,
    t: &mut Track,
    rng: &mut SimRng,
    window: u64,
    op: impl FnOnce(&mut Track) -> gluon_storage::Result<T>,
) -> gluon_storage::Result<T> {
    let armed = t.aim(fs, rng, window);
    let r = op(t);
    if armed {
        t.note_aimed(fs, &r);
    }
    r
}

fn no_after(_: &Db, _: &SimFs, _: &View, _: &str) {}

fn ec_on(mut o: Options) -> Options {
    o.block_cache_bytes = 8 << 20;
    o.entry_cache_share = 50;
    o.entry_cache_max_entry_bytes = 1024;
    o.memory_budget = 1 << 40;
    o
}

/// `crash`: range ops (bounded and unbounded) in the random mix, with
/// syncs, flushes and snapshots; the model checked in-cycle by `get`,
/// scans both ways and `get_at` on live snapshots, and after each reopen.
pub fn random_mix() {
    let case = Case {
        name: "crash: range deletes in the random mix",
        opts: small(Background::Inline),
        cycles: 4,
        steps: 40,
        cut_window: 120,
        aimed_pct: 0,
    };
    let step = |db: &Db, _fs: &SimFs, t: &mut Track, rng: &mut SimRng, i: u64| {
        match rng.below(20) {
            0 => t.flush(db)?,
            1 => t.sync_wal(db)?,
            2 => t.snapshot(db, 2),
            _ => write_some(db, t, rng, 30, i)?,
        }
        if i % 10 == 9 {
            t.check(db, rng, &format!("step {i}"));
        }
        Ok(())
    };
    let seen = run_seeds(&case, &seeds(DEFAULT_SEEDS), &step, &no_after);
    assert!(
        seen.cut_inside > 0,
        "{}: no cut landed inside a cycle: {seen:?}",
        case.name
    );
}

/// `bg_crash`: cuts aimed inside a flush whose memtable holds fragments,
/// and inside a compaction whose fragments span its output cuts (4 KiB
/// tables), in `Manual` mode (the background steps run on this thread).
pub fn cut_inside_flush_and_compaction() {
    let mut o = small(Background::Manual);
    o.memtable_bytes = 32 << 10;
    o.table_bytes = 4096;
    o.l0_compaction_trigger = 2;
    let case = Case {
        name: "bg_crash: cuts inside flushes and compactions with fragments",
        opts: o,
        cycles: 4,
        steps: 30,
        cut_window: 200,
        aimed_pct: 60,
    };
    let step = |db: &Db, fs: &SimFs, t: &mut Track, rng: &mut SimRng, i: u64| {
        while db.shape().imms >= 2 {
            if !db.run_background_once()? {
                break;
            }
        }
        match rng.below(8) {
            0 => {
                // A wide range delete over everything, then a flush.
                t.write(db, &[Op::Range(b"k".to_vec(), Some(b"l".to_vec()))], false)?;
                aimed(fs, t, rng, 40, |t| t.flush(db))?;
            }
            1 => {
                aimed(fs, t, rng, 60, |_| db.run_background_once())?;
            }
            2 => aimed(fs, t, rng, 40, |t| t.flush(db))?,
            _ => write_some(db, t, rng, 25, i)?,
        }
        if i % 10 == 9 {
            t.check(db, rng, &format!("step {i}"));
        }
        Ok(())
    };
    let seen = run_seeds(&case, &seeds(DEFAULT_SEEDS), &step, &no_after);
    assert!(
        seen.landed > 0,
        "{}: no aimed cut landed: {seen:?}",
        case.name
    );
}

/// `compact_all_crash`: `compact_all` with range deletes and the carry
/// (no drop yet), cuts aimed inside it.
pub fn compact_all_carry() {
    let mut o = small(Background::Inline);
    o.table_bytes = 4096;
    o.l0_compaction_trigger = 8;
    let case = Case {
        name: "compact_all_crash: compact_all with the carry",
        opts: o,
        cycles: 4,
        steps: 30,
        cut_window: 200,
        aimed_pct: 60,
    };
    let step = |db: &Db, fs: &SimFs, t: &mut Track, rng: &mut SimRng, i: u64| {
        match rng.below(10) {
            0 | 1 => aimed(fs, t, rng, 80, |t| t.compact_all(db))?,
            2 => t.flush(db)?,
            3 => t.snapshot(db, 2),
            _ => write_some(db, t, rng, 30, i)?,
        }
        if i % 10 == 9 {
            t.check(db, rng, &format!("step {i}"));
        }
        Ok(())
    };
    let seen = run_seeds(&case, &seeds(DEFAULT_SEEDS), &step, &no_after);
    assert!(
        seen.landed > 0,
        "{}: no aimed cut landed: {seen:?}",
        case.name
    );
}

/// `flush_drop_crash`: a snapshot live across a range delete; pruning at
/// flush and at compaction keeps what it reads (checked in-cycle at the
/// snapshot), and cuts land inside those flushes and compactions.
pub fn snapshot_across_range_delete() {
    let mut o = small(Background::Inline);
    o.l0_compaction_trigger = 2;
    let case = Case {
        name: "flush_drop_crash: a snapshot across a range delete",
        opts: o,
        cycles: 4,
        steps: 24,
        cut_window: 150,
        aimed_pct: 60,
    };
    let step = |db: &Db, fs: &SimFs, t: &mut Track, rng: &mut SimRng, i: u64| {
        match i % 6 {
            0 => {
                for _ in 0..4 {
                    write_some(db, t, rng, 0, i)?;
                }
                t.snapshot(db, 2);
            }
            1 | 2 => {
                let r = range_op(rng);
                t.write(db, &[r], false)?;
            }
            3 => aimed(fs, t, rng, 40, |t| t.flush(db))?,
            4 => {
                t.check(db, rng, &format!("step {i}: after the flush"));
                aimed(fs, t, rng, 60, |_| db.compact())?;
            }
            _ => t.check(db, rng, &format!("step {i}: after the compaction")),
        }
        Ok(())
    };
    // Few cuts land in this case, and a debug build runs a fifth of the seeds.
    let seen = run_seeds(&case, &seeds(3 * DEFAULT_SEEDS), &step, &no_after);
    assert!(
        seen.landed > 0,
        "{}: no aimed cut landed: {seen:?}",
        case.name
    );
}

/// `entry_cache_crash`: the cache full and hot (every key read twice)
/// when a range delete over the hot keys commits; reads after it miss;
/// then the cycle ends in a crash.
pub fn hot_cache_then_range_delete() {
    let case = Case {
        name: "entry_cache_crash: a hot cache, then a range delete",
        opts: ec_on(small(Background::Inline)),
        cycles: 4,
        steps: 12,
        cut_window: 300,
        aimed_pct: 0,
    };
    let step = |db: &Db, _fs: &SimFs, t: &mut Track, rng: &mut SimRng, i: u64| {
        for j in 0..10u64 {
            let k = format!("k{:03}", (i * 10 + j) % 200).into_bytes();
            let v = value(rng, i * 10 + j);
            t.write(db, &[Op::Put(k, v)], false)?;
        }
        let keys: Vec<Vec<u8>> = t.model.keys().cloned().collect();
        for k in &keys {
            db.get(k)?;
            db.get(k)?;
        }
        let r = range_op(rng);
        t.write(db, &[r], rng.chance(1, 3))?;
        check::gets(
            db,
            &t.model,
            At::latest(db),
            &keys,
            &format!("step {i}: after the range delete"),
        );
        Ok(())
    };
    let seen = run_seeds(&case, &seeds(DEFAULT_SEEDS), &step, &no_after);
    assert!(seen.cycles > 0, "{}: {seen:?}", case.name);
}

/// `g3c_crash`: an entry-free table (a flush of a memtable holding only
/// range deletes), with cuts aimed in a narrow window before it — so they
/// land between its file's `sync_dir` and its manifest edit, and between
/// the edit and the WAL segment's deletion; every recovered tag 8 table
/// is readable and the store's last sequence is at least its
/// `rd_max_seq`.
pub fn entry_free_table_cuts() {
    let case = Case {
        name: "g3c_crash: entry-free tables",
        opts: small(Background::Inline),
        cycles: 6,
        steps: 8,
        cut_window: 60,
        aimed_pct: 80,
    };
    let step = |db: &Db, fs: &SimFs, t: &mut Track, rng: &mut SimRng, i: u64| {
        write_some(db, t, rng, 0, i)?;
        t.flush(db)?;
        for _ in 0..1 + rng.below(3) {
            let r = range_op(rng);
            t.write(db, &[r], false)?;
        }
        // A flush of range deletes only: an entry-free table.
        aimed(fs, t, rng, 12, |t| t.flush(db))?;
        Ok(())
    };
    let after = |db: &Db, fs: &SimFs, _: &View, ctx: &str| {
        let last = db.snapshot().seq();
        for (_, m) in disk::tables(fs) {
            if let Some(rd) = m.rd {
                assert!(
                    last >= rd.max_seq,
                    "{ctx}: last sequence {last} below table {}'s rd_max_seq {}",
                    m.number,
                    rd.max_seq
                );
                assert!(
                    !disk::table_frags(fs, &m).is_empty(),
                    "{ctx}: tag 8 table {} without fragments",
                    m.number
                );
            }
        }
    };
    let seen = run_seeds(&case, &seeds(DEFAULT_SEEDS), &step, &after);
    assert!(
        seen.landed > 0,
        "{}: no aimed cut landed: {seen:?}",
        case.name
    );
}

/// `g3c_crash`: a tombstone-only table that holds the store's newest
/// sequence (a range delete is the last write, flushed, then the WAL is
/// gone): reopen recovers that sequence, so the next write is numbered
/// above it and reads stay right.
pub fn tombstone_only_table_holds_last_seq() {
    for kind in [CrashKind::PowerLoss, CrashKind::Process] {
        let ctx = format!("tombstone-only table, {kind:?}");
        let fs = SimFs::new();
        let o = small(Background::Inline);
        let db = open(&fs, &o).unwrap();
        db.put(b"k050", b"v").unwrap();
        db.flush().unwrap();
        let r = db.delete_range(b"k", Some(b"l")).unwrap();
        db.flush().unwrap();
        let tables = disk::tables(&fs);
        let rd_max = tables
            .iter()
            .filter_map(|(_, t)| t.rd.map(|r| r.max_seq))
            .max();
        assert_eq!(rd_max, Some(r), "{ctx}: the newest table holds {r}");
        assert!(
            tables
                .iter()
                .any(|(_, t)| t.entries == 0 && t.rd.is_some_and(|x| x.max_seq == r)),
            "{ctx}: an entry-free table holds {r}: {tables:?}"
        );
        drop(db);
        let mut rng = SimRng::new(0x049d_3c00);
        let img = fs.crash(kind, &mut rng);
        let db = open(&img, &o).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
        assert_eq!(db.snapshot().seq(), r, "{ctx}: the recovered last sequence");
        assert_eq!(
            db.get(b"k050").unwrap(),
            None,
            "{ctx}: k050 under the range delete"
        );
        let s = db.put(b"k050", b"new").unwrap();
        assert_eq!(s, r + 1, "{ctx}: the next write's sequence");
        assert_eq!(
            db.get(b"k050").unwrap().as_deref(),
            Some(&b"new"[..]),
            "{ctx}"
        );
    }
}

/// `manifest_roll_crash`: a small manifest (64 KiB) rolls while engine-made
/// tag 8 tables are live, so its snapshot and carry records hold them;
/// cuts land in flushes and compactions around the rolls; every recovered
/// tag 8 table reads back.
pub fn roll_with_tag8_tables() {
    let mut o = small(Background::Inline);
    o.max_manifest_bytes = 64 << 10;
    o.memtable_bytes = 16 << 10;
    o.table_bytes = 4096;
    o.l0_compaction_trigger = 2;
    let case = Case {
        name: "manifest_roll_crash: rolls holding tag 8 tables",
        opts: o,
        cycles: 3,
        steps: 60,
        cut_window: 400,
        aimed_pct: 50,
    };
    let step = |db: &Db, fs: &SimFs, t: &mut Track, rng: &mut SimRng, i: u64| {
        write_some(db, t, rng, 40, i)?;
        if i % 3 == 2 {
            aimed(fs, t, rng, 120, |t| t.flush(db))?;
        }
        if i % 20 == 19 {
            t.check(db, rng, &format!("step {i}"));
        }
        Ok(())
    };
    let after = |db: &Db, fs: &SimFs, _: &View, ctx: &str| {
        let _ = db;
        for (_, m) in disk::tables(fs) {
            if m.rd.is_some() {
                assert!(
                    !disk::table_frags(fs, &m).is_empty(),
                    "{ctx}: tag 8 table {} without fragments",
                    m.number
                );
            }
        }
    };
    let seen = run_seeds(&case, &seeds(DEFAULT_SEEDS), &step, &after);
    assert!(seen.cycles > 0, "{}: {seen:?}", case.name);
}

/// Walks `it` (opened at `s` over the model `m`) by random steps. With
/// `sought = Some(k)` the caller already positioned `it` by `seek(k)`: the
/// model starts at that position, and `it` is checked there first.
fn walk(
    it: &mut DbIter<'_>,
    m: &Model,
    s: u64,
    sought: Option<&[u8]>,
    pool: &[Vec<u8>],
    rng: &mut SimRng,
    ctx: &str,
) {
    let mut c = Cursor::new(m.bounded(s, None, None), None);
    if let Some(k) = sought {
        let i = c.want.partition_point(|(w, _)| w.as_slice() < k);
        c.pos = if i < c.want.len() {
            MPos::At(i)
        } else {
            MPos::Invalid
        };
        c.check(it, &format!("{ctx}: at its seek {}", show(k)));
    }
    for j in 0..12 {
        let st = match rng.below(6) {
            0 => IStep::Seek(check::probe(rng, pool)),
            1 => IStep::SeekForPrev(check::probe(rng, pool)),
            2 | 3 => IStep::Next,
            _ => IStep::Prev,
        };
        st.apply(it, &mut c, &format!("{ctx}: step {j}"));
    }
}

/// `table_cache_crash`: tables with fragments evicted and reloaded under
/// `max_open_files = 4` and a small metadata share, while an iterator
/// holds a list: within a step the iterator is opened and positioned, the
/// table cache emptied, a flush and a compaction run, and the iterator is
/// then walked against the model at its sequence.
pub fn evicted_lists_under_an_iterator() {
    let mut o = small(Background::Inline);
    o.max_open_files = Some(4);
    o.metadata_limit = Some(1);
    o.table_bytes = 4096;
    o.l0_compaction_trigger = 2;
    let case = Case {
        name: "table_cache_crash: lists evicted under an iterator",
        opts: o,
        cycles: 3,
        steps: 20,
        cut_window: 300,
        aimed_pct: 0,
    };
    let step = |db: &Db, _fs: &SimFs, t: &mut Track, rng: &mut SimRng, i: u64| {
        for _ in 0..4 {
            write_some(db, t, rng, 30, i)?;
        }
        if i % 2 == 1 {
            let m = t.model.clone();
            let s = db.snapshot().seq();
            let mut it = db.iter(IterOptions::default())?;
            it.seek(b"k")?;
            db.empty_table_cache();
            t.flush(db)?;
            db.compact()?;
            db.empty_table_cache();
            let mut pool = t.pool.clone();
            pool.sort();
            pool.dedup();
            walk(
                &mut it,
                &m,
                s,
                Some(b"k"),
                &pool,
                rng,
                &format!("step {i}: iterator at {s}"),
            );
        }
        Ok(())
    };
    let seen = run_seeds(&case, &seeds(DEFAULT_SEEDS), &step, &no_after);
    assert!(seen.cycles > 0, "{}: {seen:?}", case.name);
}

/// `iter_crash`: iterators across compactions whose inputs carry
/// fragments: opened, then a flush and a compaction run (Inline), then
/// walked against the model at their sequence; cuts land anywhere.
pub fn iterators_across_carrying_compactions() {
    let mut o = small(Background::Inline);
    o.table_bytes = 4096;
    o.l0_compaction_trigger = 2;
    let case = Case {
        name: "iter_crash: iterators across carrying compactions",
        opts: o,
        cycles: 3,
        steps: 20,
        cut_window: 300,
        aimed_pct: 0,
    };
    let step = |db: &Db, _fs: &SimFs, t: &mut Track, rng: &mut SimRng, i: u64| {
        for _ in 0..4 {
            write_some(db, t, rng, 35, i)?;
        }
        let m = t.model.clone();
        let s = db.snapshot().seq();
        let mut it = db.iter(IterOptions::default())?;
        t.flush(db)?;
        db.compact()?;
        write_some(db, t, rng, 50, i)?;
        let mut pool = t.pool.clone();
        pool.sort();
        pool.dedup();
        walk(
            &mut it,
            &m,
            s,
            None,
            &pool,
            rng,
            &format!("step {i}: iterator at {s}"),
        );
        Ok(())
    };
    let seen = run_seeds(&case, &seeds(DEFAULT_SEEDS), &step, &no_after);
    assert!(seen.cycles > 0, "{}: {seen:?}", case.name);
}

/// Replaces the file at `path` in `fs` with `bytes`, synced.
fn rewrite(fs: &SimFs, path: &std::path::Path, bytes: &[u8]) {
    fs.remove(path).unwrap();
    let mut f = fs.create(path).unwrap();
    f.append(bytes).unwrap();
    f.sync().unwrap();
    fs.sync_dir(path.parent().unwrap()).unwrap();
}

/// `wal_crash` at the engine: records holding op 3, now replayed. Three
/// synced batches (op 3 alone, op 3 beside puts, an unbounded op 3 from
/// the empty key); the image after a process crash holds them all. The
/// last record cut at every offset recovers exactly the first two batches
/// (`Db::open`, then every read path); a byte flipped anywhere in it
/// stops recovery before it (the first two batches), or fails the open
/// with `Corruption`; never a panic, never another state.
pub fn op3_records_torn_or_damaged() {
    let o = small(Background::Inline);
    let fs = SimFs::new();
    let db = open(&fs, &o).unwrap();
    let mut m = Model::default();
    let mut views: Vec<View> = vec![View::new()];
    let batches: [Vec<Op>; 3] = [
        vec![
            Op::Put(b"a1".to_vec(), b"x".to_vec()),
            Op::Put(b"b1".to_vec(), b"y".to_vec()),
            Op::Range(b"a".to_vec(), Some(b"b".to_vec())),
        ],
        vec![
            Op::Put(b"c1".to_vec(), vec![7; 300]),
            Op::Range(b"b".to_vec(), None),
        ],
        vec![
            Op::Put(b"d1".to_vec(), b"z".to_vec()),
            Op::Range(Vec::new(), None),
        ],
    ];
    let mut before_last = Default::default();
    for (i, b) in batches.iter().enumerate() {
        if i == 2 {
            before_last = disk::wal_files(&fs);
        }
        let last = db.write(&super::batch(b), true).unwrap();
        m.apply_batch(b, last);
        let mut v = views.last().unwrap().clone();
        super::crash::apply_view(&mut v, b);
        views.push(v);
    }
    let mut rng = SimRng::new(0x049d_3a10);
    let img = fs.crash(CrashKind::Process, &mut rng);
    drop(db);
    let after = disk::wal_files(&img);
    let (name, bytes) = after
        .iter()
        .find(|(n, b)| {
            before_last
                .get(*n)
                .is_none_or(|old: &Vec<u8>| old.len() < b.len())
        })
        .map(|(n, b)| (n.clone(), b.clone()))
        .expect("the segment the last record went to");
    let start = before_last.get(&name).map_or(0, Vec::len);
    assert!(start < bytes.len(), "fixture: the last record's bytes");
    let path = disk::wal_dir().join(&name);
    let want = &views[2];
    let check_state = |db: &Db, ctx: &str| {
        let got: View = db
            .scan(b"", None, usize::MAX)
            .unwrap()
            .into_iter()
            .collect();
        assert!(
            got == *want,
            "{ctx}: recovered {}, want the first two batches ({})",
            super::crash::show_view(&got),
            super::crash::show_view(want)
        );
    };
    // Torn: cut at every offset inside the last record.
    for cut in start..bytes.len() {
        let f = img.fork();
        rewrite(&f, &path, &bytes[..cut]);
        let ctx = format!("the last record cut at {cut} of {start}..{}", bytes.len());
        let db = open(&f, &o).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        check_state(&db, &ctx);
    }
    // The whole record: all three batches.
    let db = open(&img.fork(), &o).unwrap();
    let got: View = db
        .scan(b"", None, usize::MAX)
        .unwrap()
        .into_iter()
        .collect();
    assert_eq!(got, views[3], "the intact WAL replays all three batches");
    check::full(&db, &m, At::latest(&db), "the intact WAL");
    drop(db);
    // Damaged: a byte flipped anywhere in the last record.
    let mut stopped = 0;
    for at in start..bytes.len() {
        let f = img.fork();
        let mut b = bytes.clone();
        b[at] ^= 0x5A;
        rewrite(&f, &path, &b);
        let ctx = format!(
            "the last record's byte {at} flipped ({start}..{})",
            bytes.len()
        );
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| open(&f, &o)));
        match r {
            Err(_) => panic!("{ctx}: the open panicked"),
            Ok(Ok(db)) => {
                check_state(&db, &ctx);
                stopped += 1;
            }
            Ok(Err(gluon_storage::Error::Corruption(_))) => {}
            Ok(Err(e)) => panic!("{ctx}: open failed with {e}, not Corruption"),
        }
    }
    eprintln!(
        "wal_crash op 3: {} flipped bytes: {stopped} stopped before the record, the rest Corruption",
        bytes.len() - start
    );
}
