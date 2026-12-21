//! Slice 023, acceptance 4 and requirement 3: `compact_all` in `Threads`
//! mode, with writers, readers and the background workers running.
//!
//! The `HookFs` seam of `bg_util` holds a compaction at its first output
//! append. Tables written by the flush worker (thread `gluon-flush`) are
//! never held, so flushes go on while a compaction is held; every other
//! table append (a `compact_all` step on whatever thread runs it, or a
//! background compaction) is.
//!
//! - Writers and readers during `compact_all`: the call is held mid-merge
//!   while writers write enough to flush several L0 tables (writes and
//!   flushes continue, requirement 3) and readers check the latest view
//!   and a snapshot taken before the call. Afterwards the data matches the
//!   model; every table that existed at the start, and every write before
//!   the call, is in the levels below L0, with L1..D−1 empty; L0 holds
//!   only tables flushed after the call started (they may remain).
//! - `compact_all` waits for a running background compaction: none of its
//!   steps writes or edits while one is held.
//! - A background compaction waits for `compact_all`'s step: while a step
//!   is held and L0 is over its trigger, no second compaction starts.
//!
//! Wall-clock time appears only in hang guards and in the windows that
//! give a wrong implementation the chance to overlap; no assertion depends
//! on timing in the passing case.

mod bg_util;
mod compact_all_util;
mod flush_drop_util;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use bg_util::{
    Ev, Gate, HookFs, Model, OpenOnDrop, is_manifest, is_table, pairs, wait_until, within,
};
use compact_all_util::*;
use flush_drop_util::{diff, show};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, Options};

const LONG: Duration = Duration::from_secs(60);

fn thread_name() -> String {
    thread::current().name().unwrap_or("").to_string()
}

fn build_options(mode: Background) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 1 << 20;
        o.block_bytes = 256;
        o.table_bytes = 1024;
        o.l0_compaction_trigger = 10_000;
        o.l0_stop_trigger = 10_000;
        // Slice 040: 16 times v1's 16 KiB, as the 1 KiB `table_bytes`
        // outputs are 16 KiB tables v2 (four pages at least).
        o.level_base_bytes = 256 << 10;
        o.level_multiplier = 16;
        o.block_cache_bytes = 0;
        o.background = mode;
        o.max_imms = 8;
        o
    }
}

fn value(tag: &str, n: u64, rng: &mut SimRng) -> Vec<u8> {
    let mut v = format!("{tag}:{n:06}:").into_bytes();
    let pad = 20 + rng.below(40) as usize;
    v.extend((0..pad).map(|_| b'a' + rng.below(26) as u8));
    v
}

/// Builds a store in L1 and L2 with L0 tables and a memtable, in `Inline`
/// mode, and closes it. Returns the model.
fn build(fs: &Arc<dyn Fs>, seed: u64) -> Model {
    let db = Db::open(Arc::clone(fs), dir(), build_options(Background::Inline)).unwrap();
    let mut rng = SimRng::new(seed);
    let mut m = Model::new();
    let u = keys(400);
    for (i, k) in u.iter().enumerate() {
        let v = value("s0", i as u64, &mut rng);
        db.put(k, &v).unwrap();
        m.insert(k.clone(), v);
    }
    db.flush().unwrap();
    db.compact().unwrap();
    for (i, k) in u.iter().enumerate() {
        if i % 7 == 0 {
            db.delete(k).unwrap();
            m.remove(k);
        } else if i % 3 == 0 {
            let v = value("s1", i as u64, &mut rng);
            db.put(k, &v).unwrap();
            m.insert(k.clone(), v);
        }
    }
    db.flush().unwrap();
    for (i, k) in u.iter().enumerate() {
        if i % 11 == 0 {
            let v = value("s2", i as u64, &mut rng);
            db.put(k, &v).unwrap();
            m.insert(k.clone(), v);
        }
    }
    let s = db.shape();
    assert_eq!(non_empty(&s), [0, 1, 2], "fixture: {s:?}");
    db.close().unwrap();
    m
}

fn check_db(db: &Db, m: &Model, ctx: &str) {
    let got = db.scan(b"", None, usize::MAX).unwrap();
    let want = pairs(m);
    if got != want {
        panic!("{ctx}: full scan: {}", diff(&got, &want));
    }
    for (k, v) in m {
        assert_eq!(
            db.get(k).unwrap().as_ref(),
            Some(v),
            "{ctx}: get {}",
            show(k)
        );
    }
}

/// Waits until a compaction is held at the gate. If `compactor` (the
/// thread running `compact_all`) ends first, fails at once with its panic
/// or its result.
fn wait_held(gate: &Gate, compactor: JoinHandle<CallResult>) -> JoinHandle<CallResult> {
    wait_until(LONG, || gate.waiting() >= 1 || compactor.is_finished());
    if gate.waiting() >= 1 {
        return compactor;
    }
    if compactor.is_finished() {
        match compactor.join() {
            Err(p) => std::panic::resume_unwind(p),
            Ok(r) => panic!("compact_all returned {r:?} before writing a compaction output"),
        }
    }
    panic!("compact_all never wrote a compaction output");
}

type CallResult = gluon_storage::Result<()>;

/// Gates every table append except the flush worker's, while `armed`.
fn gate_compactions(fs: &HookFs, gate: &Arc<Gate>, armed: &Arc<AtomicBool>) {
    let (gate, armed) = (Arc::clone(gate), Arc::clone(armed));
    fs.set_hook(move |ev| {
        if armed.load(Ordering::SeqCst)
            && matches!(ev, Ev::Append { path, .. } if is_table(path))
            && thread_name() != "gluon-flush"
        {
            gate.pass();
        }
        Ok(())
    });
}

#[test]
fn writers_and_readers_run_during_compact_all() {
    const WRITERS: u64 = 2;
    const READERS: u64 = 2;
    const WRITES: u64 = 500;
    const WKEYS: u64 = 60;

    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let fs: Arc<dyn Fs> = hook.clone();
    let raw: Arc<dyn Fs> = Arc::new(sim.clone());
    let m0 = build(&fs, 0x23_0004);

    let opts = {
        let mut o = build_options(Background::Threads);
        // Writers flush every few KiB; nothing triggers a compaction.
        o.memtable_bytes = 4096;
        o.level_base_bytes = 1 << 30;
        o.background = Background::Threads;
        o
    };
    let db = Arc::new(Db::open(Arc::clone(&fs), dir(), opts.clone()).unwrap());
    let gate = Gate::new();
    let _open = OpenOnDrop(Arc::clone(&gate));
    let start = all_numbers(&raw);
    let snap = Arc::new(db.snapshot());
    let s_start = snap.seq();
    check_db(&db, &m0, "before");

    let armed = Arc::new(AtomicBool::new(true));
    gate_compactions(&hook, &gate, &armed);
    let compactor = {
        let db = Arc::clone(&db);
        thread::Builder::new()
            .name("compact-all".into())
            .spawn(move || db.compact_all())
            .unwrap()
    };
    let compactor = wait_held(&gate, compactor);

    // Writers and readers, with the call held mid-merge.
    let stop = Arc::new(AtomicBool::new(false));
    let progress: Arc<Vec<AtomicU64>> = Arc::new((0..WRITERS).map(|_| AtomicU64::new(0)).collect());
    let finals: Arc<Mutex<Model>> = Arc::default();
    let mut writers = Vec::new();
    for w in 0..WRITERS {
        let (db, progress, finals) = (Arc::clone(&db), Arc::clone(&progress), Arc::clone(&finals));
        writers.push(thread::spawn(move || {
            let mut rng = SimRng::new(0x23_0100 + w);
            let mut mine = Model::new();
            for n in 1..=WRITES {
                let k = format!("w{w}-{:03}", n % WKEYS).into_bytes();
                let v = value(&format!("w{w}"), n, &mut rng);
                db.put(&k, &v).unwrap();
                mine.insert(k, v);
                let c = format!("{n:06}").into_bytes();
                db.put(format!("w{w}-count").as_bytes(), &c).unwrap();
                mine.insert(format!("w{w}-count").into_bytes(), c);
                progress[w as usize].store(n, Ordering::SeqCst);
            }
            finals.lock().unwrap().extend(mine);
        }));
    }
    let mut readers = Vec::new();
    for r in 0..READERS {
        let (db, snap, stop, m0) = (
            Arc::clone(&db),
            Arc::clone(&snap),
            Arc::clone(&stop),
            m0.clone(),
        );
        readers.push(thread::spawn(move || {
            let mut rng = SimRng::new(0x23_0200 + r);
            let u = keys(400);
            let mut seen = vec![0u64; WRITERS as usize];
            let mut i = 0u64;
            while !stop.load(Ordering::SeqCst) || i < 20 {
                i += 1;
                let k = &u[rng.below(u.len() as u64) as usize];
                assert_eq!(
                    db.get(k).unwrap().as_ref(),
                    m0.get(k),
                    "reader {r}: get {}",
                    show(k)
                );
                assert_eq!(
                    db.get_at(&snap, k).unwrap().as_ref(),
                    m0.get(k),
                    "reader {r}: get_at {} at the snapshot before compact_all",
                    show(k)
                );
                for (w, last) in seen.iter_mut().enumerate() {
                    if let Some(c) = db.get(format!("w{w}-count").as_bytes()).unwrap() {
                        let n: u64 = String::from_utf8(c).unwrap().parse().unwrap();
                        assert!(
                            n >= *last,
                            "reader {r}: writer {w}'s counter went back: {n} < {last}"
                        );
                        *last = n;
                    }
                }
                if i.is_multiple_of(25) {
                    let got = db.scan_at(&snap, b"", None, usize::MAX).unwrap();
                    let want = pairs(&m0);
                    assert!(
                        got == want,
                        "reader {r}: snapshot scan: {}",
                        diff(&got, &want)
                    );
                    // The writers' keys all start with `w`; the `FF` keys
                    // sort after them.
                    let all = db.scan(b"", None, usize::MAX).unwrap();
                    let fixed: Vec<_> = all
                        .into_iter()
                        .filter(|(k, _)| !k.starts_with(b"w"))
                        .collect();
                    assert!(
                        fixed == want,
                        "reader {r}: scan of the keys written before compact_all: {}",
                        diff(&fixed, &want)
                    );
                }
            }
            i
        }));
    }

    // Flushes go on while the step is held.
    let flushed = wait_until(LONG, || {
        db.shape().tables.first().copied().unwrap_or(0) >= 4
    });
    assert!(
        flushed,
        "writers did not flush L0 tables while compact_all was held: {:?}",
        db.shape()
    );
    assert_eq!(
        gate.waiting(),
        1,
        "a second compaction runs beside compact_all"
    );
    gate.open();
    let r = within("compact_all", LONG, move || compactor.join().unwrap());
    r.unwrap_or_else(|e| panic!("compact_all: {e}"));
    for w in writers {
        w.join().unwrap();
    }
    stop.store(true, Ordering::SeqCst);
    for r in readers {
        assert!(r.join().unwrap() > 0);
    }
    armed.store(false, Ordering::SeqCst);

    let mut m = m0.clone();
    m.extend(finals.lock().unwrap().clone());
    check_db(&db, &m, "after");
    let got = db.scan_at(&snap, b"", None, usize::MAX).unwrap();
    assert!(
        got == pairs(&m0),
        "snapshot after: {}",
        diff(&got, &pairs(&m0))
    );

    // The shape: D is L2. L1 is empty, nothing below L2; every table of the
    // start is gone; L0 holds only tables flushed after the start.
    let st = flush_drop_util::manifest(&raw, dir());
    let s = db.shape();
    assert!(
        st.levels.get(1).is_none_or(Vec::is_empty),
        "L1 holds tables after compact_all: {s:?}"
    );
    assert!(st.levels.len() <= 3, "tables below D = L2: {s:?}");
    assert!(
        st.levels.get(2).is_some_and(|l| !l.is_empty()),
        "L2 is empty: {s:?}"
    );
    let left: BTreeSet<u64> = all_numbers(&raw).intersection(&start).copied().collect();
    assert!(left.is_empty(), "tables of the start survive: {left:?}");
    for t in st.levels.first().into_iter().flatten() {
        assert!(
            t.min_seq > s_start,
            "L0 table {} holds seq {} from before the call (start {s_start}): {s:?}",
            t.number,
            t.min_seq
        );
    }
    for t in st.levels.iter().skip(1).flatten() {
        assert!(
            t.max_seq <= s_start,
            "table {} below L0 holds seq {}, written after the call started ({s_start}): \
             only L0 tables flushed before step 0 picked them are moved",
            t.number,
            t.max_seq
        );
    }

    drop(snap);
    drop(_open);
    let db = Arc::try_unwrap(db).expect("one handle");
    db.close().unwrap();
    let db = Db::open(fs, dir(), opts).unwrap();
    check_db(&db, &m, "after reopen");
}

#[test]
fn compact_all_waits_for_a_running_background_compaction() {
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let fs: Arc<dyn Fs> = hook.clone();
    let raw: Arc<dyn Fs> = Arc::new(sim.clone());
    let opts = {
        let mut o = build_options(Background::Threads);
        o.l0_compaction_trigger = 2;
        o.level_base_bytes = 1 << 30;
        o.background = Background::Threads;
        o
    };
    let db = Arc::new(Db::open(Arc::clone(&fs), dir(), opts.clone()).unwrap());
    let gate = Gate::new();
    let _open = OpenOnDrop(Arc::clone(&gate));
    let mut rng = SimRng::new(0x23_0005);
    let mut m = Model::new();
    let u = keys(300);

    // Hold the worker's compaction; flag any other compaction write or any
    // manifest edit off the flush worker while it is held.
    let overlap = Arc::new(Mutex::new(None::<String>));
    {
        let (gate, overlap) = (Arc::clone(&gate), Arc::clone(&overlap));
        hook.set_hook(move |ev| {
            let name = thread_name();
            let table_write = matches!(ev, Ev::Create(p) if is_table(p))
                || matches!(ev, Ev::Append { path, .. } if is_table(path));
            let edit = matches!(ev, Ev::Append { path, .. } if is_manifest(path));
            if name == "gluon-compact" && table_write {
                gate.pass();
            } else if name != "gluon-flush"
                && (table_write || edit)
                && !gate.is_open()
                && gate.waiting() > 0
            {
                overlap.lock().unwrap().get_or_insert(format!(
                    "{name}: {:?} while a background compaction is held",
                    ev
                ));
            }
            Ok(())
        });
    }
    for (i, k) in u.iter().enumerate() {
        let v = value("a", i as u64, &mut rng);
        db.put(k, &v).unwrap();
        m.insert(k.clone(), v);
    }
    db.flush().unwrap();
    for (i, k) in u.iter().enumerate().step_by(2) {
        let v = value("b", i as u64, &mut rng);
        db.put(k, &v).unwrap();
        m.insert(k.clone(), v);
    }
    db.flush().unwrap();
    assert!(
        gate.wait_waiters(1, LONG),
        "the L0 trigger did not start a background compaction: {:?}",
        db.shape()
    );
    for (i, k) in u.iter().enumerate().step_by(5) {
        let v = value("c", i as u64, &mut rng);
        db.put(k, &v).unwrap();
        m.insert(k.clone(), v);
    }

    let done = Arc::new(AtomicBool::new(false));
    let compactor = {
        let (db, done) = (Arc::clone(&db), Arc::clone(&done));
        thread::Builder::new()
            .name("compact-all".into())
            .spawn(move || {
                let r = db.compact_all();
                done.store(true, Ordering::SeqCst);
                r
            })
            .unwrap()
    };
    // Its flush runs (the flush worker is free), then it must wait.
    let ran_beside = || done.load(Ordering::SeqCst) || overlap.lock().unwrap().is_some();
    let flushed = wait_until(LONG, || {
        ran_beside()
            || compactor.is_finished()
            || db.shape().tables.first().copied().unwrap_or(0) >= 3
    });
    if compactor.is_finished() && !done.load(Ordering::SeqCst) {
        // It panicked: report that, not a timeout.
        if let Err(p) = compactor.join() {
            std::panic::resume_unwind(p);
        }
        unreachable!("compact_all returned without setting `done`");
    }
    assert!(
        !ran_beside(),
        "compact_all ran beside a held background compaction: done {}, {:?}",
        done.load(Ordering::SeqCst),
        overlap.lock().unwrap()
    );
    assert!(flushed, "compact_all's flush did not run: {:?}", db.shape());
    let moved = wait_until(Duration::from_millis(300), || {
        done.load(Ordering::SeqCst) || overlap.lock().unwrap().is_some()
    });
    assert!(
        !moved,
        "compact_all ran beside a held background compaction: done {}, {:?}",
        done.load(Ordering::SeqCst),
        overlap.lock().unwrap()
    );
    gate.open();
    let r = within("compact_all", LONG, move || compactor.join().unwrap());
    r.unwrap_or_else(|e| panic!("compact_all: {e}"));
    assert_eq!(*overlap.lock().unwrap(), None);
    db.compact().unwrap();
    check_db(&db, &m, "after");
    let s = db.shape();
    assert_eq!(non_empty(&s), [1], "everything in L1: {s:?}");
    assert_eq!(
        table_file_numbers(&*raw),
        all_numbers(&raw),
        "stray table files"
    );
}

#[test]
fn a_background_compaction_waits_for_compact_all() {
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let fs: Arc<dyn Fs> = hook.clone();
    let opts = {
        let mut o = build_options(Background::Threads);
        o.memtable_bytes = 4096;
        o.l0_compaction_trigger = 2;
        o.level_base_bytes = 1 << 30;
        o.background = Background::Threads;
        o
    };
    let db = Arc::new(Db::open(Arc::clone(&fs), dir(), opts.clone()).unwrap());
    let gate = Gate::new();
    let _open = OpenOnDrop(Arc::clone(&gate));
    let mut rng = SimRng::new(0x23_0006);
    let mut m = Model::new();
    let u = keys(300);
    for (i, k) in u.iter().enumerate() {
        let v = value("a", i as u64, &mut rng);
        db.put(k, &v).unwrap();
        m.insert(k.clone(), v);
    }
    db.flush().unwrap();
    db.compact().unwrap();
    assert_eq!(
        db.shape().tables.first().copied().unwrap_or(0),
        0,
        "fixture"
    );
    for (i, k) in u.iter().enumerate().step_by(9) {
        let v = value("b", i as u64, &mut rng);
        db.put(k, &v).unwrap();
        m.insert(k.clone(), v);
    }

    let armed = Arc::new(AtomicBool::new(true));
    gate_compactions(&hook, &gate, &armed);
    let compactor = {
        let db = Arc::clone(&db);
        thread::Builder::new()
            .name("compact-all".into())
            .spawn(move || db.compact_all())
            .unwrap()
    };
    let compactor = wait_held(&gate, compactor);
    // A writer pushes L0 over its trigger while the step is held.
    let writer = {
        let db = Arc::clone(&db);
        thread::spawn(move || {
            let mut rng = SimRng::new(0x23_0007);
            let mut mine = Model::new();
            for n in 0..400u64 {
                let k = format!("w-{:03}", n % 80).into_bytes();
                let v = value("w", n, &mut rng);
                db.put(&k, &v).unwrap();
                mine.insert(k, v);
            }
            mine
        })
    };
    assert!(
        wait_until(LONG, || db.shape().tables.first().copied().unwrap_or(0)
            >= 3),
        "the writer did not flush: {:?}",
        db.shape()
    );
    let second = wait_until(Duration::from_millis(300), || gate.waiting() > 1);
    assert!(
        !second,
        "a background compaction started beside compact_all's step ({} held)",
        gate.waiting()
    );
    gate.open();
    let r = within("compact_all", LONG, move || compactor.join().unwrap());
    r.unwrap_or_else(|e| panic!("compact_all: {e}"));
    m.extend(writer.join().unwrap());
    db.compact().unwrap();
    check_db(&db, &m, "after");
}
