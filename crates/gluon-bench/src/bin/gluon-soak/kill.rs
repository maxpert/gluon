//! `gluon-soak kill`: a child process writes, the parent kills it with
//! `SIGKILL`, opens the store and checks it, and the next child goes on.
//!
//! # What is promised
//!
//! `db.rs`, "Durability orderings": *the append hands the record to the OS
//! in one write, so a process crash never loses an acknowledged write, synced
//! or not*; and `Db::close`: *writes acknowledged without a sync may be lost
//! to a power loss (a process crash keeps them)*. So `sync_writes` makes no
//! difference here, and both settings get the same check:
//!
//! - every write the child reported as acknowledged is there;
//! - of each writer at most one more, the one it was in, which no one was
//!   told about: it may be there or not, but **whole or not at all**;
//! - nothing else: every key is exactly at that state, and every value is
//!   whole;
//! - no damage: the open sets no log segment aside, `Db::verify` is clean;
//! - a checkpoint the child reported as made opens and is complete. One it
//!   was making is refused, empty or complete (`Db::checkpoint`).
//!
//! A child reports a write **after** the store returned, so a kill between
//! the two leaves a write that is there but not reported: that is the "one
//! more" too.
//!
//! Tables an interrupted flush or compaction leaves are moved to `lost/` by
//! the next open, as documented, and never deleted by the engine. The parent
//! counts and deletes them once the store proved whole, or the disk fills.
//!
//! # Aimed kills
//!
//! The child's store runs on a [`HookFs`]. For an aimed kill the child is
//! told a phase and a step in it, for example the sync of the manifest in a
//! flush; the thread that reaches it reports that and stops there for good,
//! the others go on, and the parent kills. The other kills are at a random
//! time; what they hit is known from the child's reports of where each
//! phase begins and ends: with the pipe read to its end, a phase that began
//! and did not end was under way.
//!
//! # The child's life
//!
//! The parent kills only through its handle of the child it started, which
//! it has not waited for yet, so the process id cannot be another's. The
//! handle kills on every way out of the parent ([`Child::drop`]). If the
//! parent itself is killed, the child's standard input closes, and the child
//! ends itself.

use std::cell::Cell;
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::fd::AsFd;
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::{Command, ExitCode, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use gluon_storage::fs::StdFs;
use gluon_storage::{Db, Error, Options};
use serde_json::json;

use crate::hook_fs::{Hook, HookFs, Step};
use crate::model::{
    Model, Rng, ScanError, View, Violation, WRITERS, alive, check_all, step, version_of,
};
use crate::{End, Opts};

const PHASES: [&str; 5] = ["open", "flush", "compaction", "rollover", "checkpoint"];
const OPEN: usize = 0;
const FLUSH: usize = 1;
const COMPACTION: usize = 2;
const ROLLOVER: usize = 3;
const CHECKPOINT: usize = 4;

/// The steps an aimed kill picks from, by phase.
const STEPS: [&[(&str, &str)]; 5] = [
    &[
        ("create", "log"),
        ("append", "log"),
        ("sync", "log"),
        ("create", "table"),
        ("sync", "table"),
        ("create", "manifest"),
        ("sync", "manifest"),
        ("rename", "current"),
        ("sync", "dir"),
        ("remove", "log"),
        ("remove", "manifest"),
    ],
    &[
        ("create", "table"),
        ("append", "table"),
        ("sync", "table"),
        ("sync", "dir"),
        ("append", "manifest"),
        ("sync", "manifest"),
        ("remove", "log"),
    ],
    &[
        ("create", "table"),
        ("append", "table"),
        ("sync", "table"),
        ("sync", "dir"),
        ("append", "manifest"),
        ("sync", "manifest"),
        ("remove", "table"),
    ],
    &[
        ("create", "log"),
        ("append", "log"),
        ("sync", "log"),
        ("sync", "dir"),
    ],
    &[
        ("link", "table"),
        ("sync", "dir"),
        ("create", "log"),
        ("sync", "log"),
        ("create", "manifest"),
        ("sync", "manifest"),
        ("rename", "current"),
    ],
];

/// The child's reports: 16 bytes each, written with one `write`, so a pipe
/// takes each whole or not at all.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Report {
    /// The store is open.
    Opened,
    /// Writer `.0` had its write `.1` acknowledged.
    Acked(u8, u32),
    Begin(u8),
    End(u8),
    /// A thread stopped at the step it was told to.
    Stopped,
    /// The checkpoint is being deleted.
    Removing,
}

impl Report {
    fn encode(self) -> [u8; 16] {
        let (tag, a, n) = match self {
            Report::Opened => (1, 0, 0),
            Report::Acked(w, n) => (2, w, n),
            Report::Begin(p) => (3, p, 0),
            Report::End(p) => (4, p, 0),
            Report::Stopped => (5, 0, 0),
            Report::Removing => (6, 0, 0),
        };
        let mut b = [0; 16];
        b[0] = tag;
        b[1] = a;
        b[4..8].copy_from_slice(&n.to_le_bytes());
        b
    }
    fn decode(b: &[u8; 16]) -> Option<Report> {
        let n = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
        Some(match b[0] {
            1 => Report::Opened,
            2 if usize::from(b[1]) < WRITERS => Report::Acked(b[1], n),
            3 if usize::from(b[1]) < PHASES.len() => Report::Begin(b[1]),
            4 if usize::from(b[1]) < PHASES.len() => Report::End(b[1]),
            5 => Report::Stopped,
            6 => Report::Removing,
            _ => return None,
        })
    }
}

// ---------------------------------------------------------------------------
// The child

thread_local! {
    /// The phase the calling thread is in.
    static PHASE: Cell<Option<usize>> = const { Cell::new(None) };
}

struct Reporter {
    pipe: Mutex<File>,
    /// Phase, operation, file, after it, and how many to let pass.
    stop_at: Option<(usize, String, String, bool, u64)>,
    passed: AtomicU64,
}

impl Reporter {
    fn send(&self, r: Report) {
        let mut p = self.pipe.lock().unwrap_or_else(PoisonError::into_inner);
        if p.write_all(&r.encode()).is_err() {
            // The parent is gone.
            std::process::exit(9);
        }
    }
    fn begin(&self, p: usize) {
        PHASE.set(Some(p));
        self.send(Report::Begin(p as u8));
    }
    fn end(&self) {
        if let Some(p) = PHASE.take() {
            self.send(Report::End(p as u8));
        }
    }
    /// Reports it and never returns.
    fn stop_here(&self) -> ! {
        self.send(Report::Stopped);
        loop {
            thread::park();
        }
    }
}

impl Hook for Reporter {
    fn at(&self, s: Step) -> io::Result<()> {
        let worker = match thread::current().name() {
            Some("gluon-flush") => Some(FLUSH),
            Some("gluon-compact") => Some(COMPACTION),
            _ => None,
        };
        // A background step begins with its first table. A writer that
        // creates a log segment is rolling over.
        if !s.after && s.op == "create" && PHASE.get().is_none() {
            match (worker, s.on) {
                (Some(p), "table") => self.begin(p),
                (None, "log") => self.begin(ROLLOVER),
                _ => {}
            }
        }
        if let Some((phase, op, on, after, skip)) = &self.stop_at
            // What a background step does after its edit is synced (it
            // deletes files) is no longer the phase, but can be aimed at.
            && PHASE.get().or(worker) == Some(*phase)
            && (s.op, s.on, s.after) == (op.as_str(), on.as_str(), *after)
            && self.passed.fetch_add(1, Ordering::SeqCst) == *skip
        {
            self.stop_here();
        }
        if worker.is_some() && s.after && (s.op, s.on) == ("sync", "manifest") {
            self.end();
        }
        Ok(())
    }
}

/// The child process: opens the store and writes until it is killed.
pub fn child(o: &Opts) -> ExitCode {
    // Lives no longer than the parent.
    thread::spawn(|| {
        let _ = io::stdin().read(&mut [0]);
        std::process::exit(9);
    });
    match child_writes(o) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("gluon-soak: the child failed: {e}");
            ExitCode::FAILURE
        }
    }
}

fn child_writes(o: &Opts) -> Result<(), String> {
    let model = Model::new(o.seed, o.size("live", "256M")?);
    let sync = o.text("sync", "0") == "1";
    let mut from = [1u32; WRITERS];
    for (f, v) in from.iter_mut().zip(o.text("from", "").split(',')) {
        *f = v.parse().map_err(|_| "--from")?;
    }
    let stop_at = match o.text("stop-at", "").split(':').collect::<Vec<_>>()[..] {
        [phase, op, on, when, skip] => Some((
            PHASES.iter().position(|p| *p == phase).ok_or("--stop-at")?,
            op.to_owned(),
            on.to_owned(),
            when == "after",
            skip.parse().map_err(|_| "--stop-at")?,
        )),
        _ => None,
    };
    let pipe = io::stdout()
        .as_fd()
        .try_clone_to_owned()
        .map_err(|e| e.to_string())?;
    let rep = Arc::new(Reporter {
        pipe: Mutex::new(File::from(pipe)),
        stop_at,
        passed: AtomicU64::new(0),
    });
    let mut opts = Options::default();
    opts.sync_writes = sync;
    rep.begin(OPEN);
    let fs = Arc::new(HookFs::new(Arc::clone(&rep) as Arc<dyn Hook>));
    let db = Db::open(fs, &o.dir.join("store"), opts).map_err(|e| format!("open: {e}"))?;
    rep.end();
    rep.send(Report::Opened);
    if o.text("mode", "write") == "open" {
        rep.stop_here();
    }
    let rate = o.size("write-rate", "128M")? as f64 / WRITERS as f64;
    let (m, db, rep) = (&model, &db, &*rep);
    thread::scope(|t| {
        let mut work: Vec<thread::ScopedJoinHandle<'_, Result<(), String>>> = Vec::new();
        for (w, &first) in from.iter().enumerate() {
            work.push(t.spawn(move || {
                let mut due = Instant::now();
                for n in first.. {
                    let op = m.op(w, n);
                    let effects = m.effects(w, &op);
                    // Planted: a write reported but not made, and half a
                    // batch, each the last thing this writer does.
                    let sets = effects.iter().filter(|e| e.1).count();
                    if n > m.load_ops() && w == 0 && o.plant == "dropped-ack" && sets > 0 {
                        rep.send(Report::Acked(0, n));
                        rep.stop_here();
                    }
                    if n > m.load_ops() && w == 0 && o.plant == "half-batch" && sets > 3 {
                        m.apply(db, w, n, &op, sync, |at| at % 2 == 0)
                            .map_err(|e| e.to_string())?;
                        rep.stop_here();
                    }
                    m.apply(db, w, n, &op, sync, |_| true)
                        .map_err(|e| format!("a write: {e}, cause {:?}", db.background_error()))?;
                    rep.end(); // A rollover, if it did one.
                    rep.send(Report::Acked(w as u8, n));
                    let bytes: usize = effects.iter().filter(|e| e.1).map(|e| m.size(e.0, n)).sum();
                    due = due.max(Instant::now() - Duration::from_millis(100))
                        + Duration::from_secs_f64(bytes as f64 / rate);
                    thread::sleep(due.saturating_duration_since(Instant::now()));
                }
                Ok(())
            }));
        }
        work.push(t.spawn(move || {
            let mut rng = Rng::derive(o.seed, u64::from(from[0]) << 8);
            let dir = o.dir.join("checkpoint");
            loop {
                thread::sleep(Duration::from_millis(100 + rng.below(700)));
                rep.begin(CHECKPOINT);
                db.checkpoint(&dir)
                    .map_err(|e| format!("checkpoint: {e}"))?;
                rep.end();
                if o.plant == "lost-checkpoint" {
                    // Planted: the parent damages this one.
                    rep.stop_here();
                }
                thread::sleep(Duration::from_millis(rng.below(300)));
                rep.send(Report::Removing);
                std::fs::remove_dir_all(&dir).map_err(|e| format!("removing it: {e}"))?;
            }
        }));
        // Any thread that returns has failed, and the process with it.
        loop {
            if let Some(i) = work.iter().position(|h| h.is_finished()) {
                let e = work.swap_remove(i).join();
                eprintln!("gluon-soak: the child failed: {e:?}");
                std::process::exit(1);
            }
            thread::sleep(Duration::from_millis(20));
        }
    })
}

// ---------------------------------------------------------------------------
// The parent

/// A child that is killed and waited for on every way out. Its standard
/// input stays open until it is gone (`wait` would close it first, and the
/// child might then end itself before the signal does).
struct Child(std::process::Child, Option<std::process::ChildStdin>);

impl Child {
    /// `SIGKILL`, by the handle of the child this process started and has not
    /// waited for. Returns whether the signal is what ended it.
    fn kill(&mut self) -> io::Result<std::process::ExitStatus> {
        self.0.kill()?;
        self.0.wait()
    }
}

impl Drop for Child {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Every key as the parent knows it: the state after each acknowledged write.
struct Known {
    /// [`crate::model::pack`]ed, as in the tracker.
    keys: Vec<u64>,
    /// The last write acknowledged, or found in the store.
    done: [u32; WRITERS],
}

impl Known {
    fn apply(&mut self, m: &Model, w: usize) {
        self.done[w] += 1;
        for (g, set) in m.effects(w, &m.op(w, self.done[w])) {
            let s = &mut self.keys[g as usize];
            *s = step(*s, self.done[w], set);
        }
    }

    /// The bounds after a kill: what is known, and one more write each.
    fn bounds(&self, m: &Model) -> (Vec<u32>, Vec<u64>) {
        let lo = self.keys.iter().map(|s| version_of(*s)).collect();
        let mut hi = self.keys.clone();
        for (w, done) in self.done.iter().enumerate() {
            let n = done + 1;
            for (g, set) in m.effects(w, &m.op(w, n)) {
                let s = &mut hi[g as usize];
                *s = step(*s, n, set);
            }
        }
        (lo, hi)
    }

    /// Checks every key of `db` against the known state or that plus one
    /// write of each writer, whole. Returns which of those are there.
    fn check(&self, m: &Model, db: &Db) -> Result<[bool; WRITERS], ScanError> {
        let is = |g: u32, s: u64, v: Option<&[u8]>| match v {
            Some(v) => alive(s) && m.is_value(g, version_of(s), v),
            None => !alive(s),
        };
        // The keys of the write each writer was in, and its state after it.
        let mut open = std::collections::BTreeMap::new();
        for (w, done) in self.done.iter().enumerate() {
            let n = done + 1;
            for (g, set) in m.effects(w, &m.op(w, n)) {
                open.insert(g, step(self.keys[g as usize], n, set));
            }
        }
        let mut old = [None; WRITERS];
        let mut new = [None; WRITERS];
        let mut one = |g: u32, v: Option<&[u8]>| -> Result<(), Violation> {
            let w = m.writer(g);
            let known = self.keys[g as usize];
            let is_old = is(g, known, v);
            let is_new = open.get(&g).is_some_and(|&s| is(g, s, v));
            if !is_old && !is_new {
                // The rule for readers says what is wrong with it.
                let hi = open.get(&g).copied().unwrap_or(known);
                let (check, why) = match m.judge(g, version_of(known), hi, v) {
                    Err(v) => ("acknowledged write lost", v.to_string()),
                    Ok(seen) => ("wrong value", format!("{seen:?}")),
                };
                return Err(Violation {
                    check,
                    detail: format!("{why}; writer {w} had write {} acknowledged", self.done[w]),
                });
            }
            if open.contains_key(&g) && is_old != is_new {
                if is_new { &mut new[w] } else { &mut old[w] }.get_or_insert(g);
            }
            Ok(())
        };
        let mut next = 0u32;
        let mut it = db.iter(gluon_storage::IterOptions::default())?;
        it.seek_to_first()?;
        while let (Some(k), Some(v)) = (it.key(), it.value()) {
            let Some(g) = m.parse_key(k).filter(|g| *g >= next) else {
                return Err(ScanError::Check(Violation {
                    check: "unknown key",
                    detail: format!("{} after key {next}", String::from_utf8_lossy(k)),
                }));
            };
            for h in next..g {
                one(h, None)?;
            }
            one(g, Some(v))?;
            next = g + 1;
            it.next()?;
        }
        // A value that could not be read: the next move returns its error.
        if it.valid() {
            it.next()?;
        }
        for h in next..m.keys() {
            one(h, None)?;
        }
        for w in 0..WRITERS {
            if let (Some(a), Some(b)) = (old[w], new[w]) {
                let name = |g: u32| String::from_utf8_lossy(&m.key(g)).into_owned();
                return Err(ScanError::Check(Violation {
                    check: "torn batch",
                    detail: format!(
                        "write {} of writer {w}, {:?}: {} has it, {} has not",
                        self.done[w] + 1,
                        m.op(w, self.done[w] + 1),
                        name(b),
                        name(a)
                    ),
                }));
            }
        }
        Ok(new.map(|n| n.is_some()))
    }
}

/// What the kills hit, and what was found.
#[derive(Debug, Default)]
struct Tally {
    /// Killed while the phase was under way, however it was aimed.
    during: [u64; PHASES.len()],
    /// Stopped at the chosen step, by phase and step.
    steps: std::collections::BTreeMap<String, u64>,
    aimed_missed: u64,
    acked: u64,
    synced_children: u64,
    unreported_there: u64,
    unreported_absent: u64,
    checkpoints_whole: u64,
    checkpoints_refused: u64,
    lost_files: u64,
    lost_bytes: u64,
    checks: u64,
    slowest_open: Duration,
}

type Found = Result<(), String>;

pub fn kill(o: &Opts) -> Result<End, String> {
    let model = Model::new(o.seed, o.size("live", "256M")?);
    let kills = o.number("kills", "200")? as u64;
    let (min, max) = (o.time("min-delay", "100ms")?, o.time("max-delay", "3s")?);
    let (max_disk, min_free) = (o.size("max-disk", "6900M")?, o.size("min-free", "512M")?);
    let mut known = Known {
        keys: vec![0; model.keys() as usize],
        done: [0; WRITERS],
    };
    let mut rng = Rng::derive(o.seed, 400);
    let mut tally = Tally::default();
    let began = Instant::now();
    let mut opening = false;
    for i in 1..=kills {
        if let Some(why) = crate::no_room(&o.dir, max_disk, min_free) {
            return Ok(End::NoSpace(why));
        }
        // A third at a random time, the rest aimed, each phase in turn.
        let phase = if opening {
            Some(OPEN)
        } else {
            [
                None,
                None,
                Some(FLUSH),
                Some(COMPACTION),
                Some(ROLLOVER),
                Some(CHECKPOINT),
            ][rng.below(6) as usize]
        };
        let at = |what: &str| format!("kill {i}, {what}");
        if let Err(why) = one_kill(
            o,
            &model,
            &mut known,
            &mut tally,
            &mut rng,
            phase,
            (min, max),
        ) {
            return Ok(End::Failed(vec![format!("{why} ({})", at("the child"))]));
        }
        // Now and then the next child is killed in its open instead, so that
        // recovery itself is cut short, up to three times in a row.
        opening = i < kills && rng.below(6) < if opening { 2 } else { 1 };
        if !opening && let Err(why) = check_store(o, &model, &mut known, &mut tally, &mut rng) {
            return Ok(End::Failed(vec![format!(
                "{why} ({})",
                at("the store after it")
            )]));
        }
        if i.is_multiple_of(20) || i == kills {
            println!("{}", summary(i, began, &tally));
        }
    }
    Ok(End::Passed)
}

fn summary(kills: u64, began: Instant, t: &Tally) -> serde_json::Value {
    let during: serde_json::Map<_, _> = PHASES
        .iter()
        .zip(t.during)
        .map(|(p, n)| ((*p).to_owned(), n.into()))
        .collect();
    json!({
        "kills": kills, "t": began.elapsed().as_secs(), "checks": t.checks,
        "killed_during": during, "stopped_at": t.steps, "aimed_but_timed": t.aimed_missed,
        "acknowledged": t.acked, "children_with_sync": t.synced_children,
        "last_write_there": t.unreported_there, "last_write_absent": t.unreported_absent,
        "checkpoints_whole": t.checkpoints_whole, "checkpoints_refused": t.checkpoints_refused,
        "lost_files_deleted": t.lost_files, "lost_bytes_deleted": t.lost_bytes,
        "slowest_open_ms": t.slowest_open.as_millis() as u64,
    })
}

/// Starts a child, kills it, and takes in what it reported.
fn one_kill(
    o: &Opts,
    m: &Model,
    known: &mut Known,
    tally: &mut Tally,
    rng: &mut Rng,
    phase: Option<usize>,
    (min, max): (Duration, Duration),
) -> Found {
    let sync = rng.permille(500);
    let step = phase.map(|p| {
        let (op, on) = STEPS[p][rng.below(STEPS[p].len() as u64) as usize];
        let when = if rng.permille(500) { "after" } else { "before" };
        let skip = match (op, on) {
            ("append", "table") => rng.below(60),
            ("sync", "dir") if p == OPEN || p == CHECKPOINT => rng.below(4),
            // The first is the store's own: a checkpoint flushes first.
            (_, "log") if p == CHECKPOINT => rng.below(2),
            _ => 0,
        };
        (p, format!("{}:{op}:{on}:{when}", PHASES[p]), skip)
    });
    let mut c = Command::new(std::env::current_exe().map_err(|e| format!("tool: {e}"))?);
    c.arg("kill-child")
        .arg("--dir")
        .arg(&o.dir)
        .args(["--seed", &o.seed.to_string()])
        .args(["--live", o.text("live", "256M")])
        .args(["--write-rate", o.text("write-rate", "128M")])
        .args(["--from", &known.done.map(|n| (n + 1).to_string()).join(",")])
        .args(["--sync", if sync { "1" } else { "0" }])
        .args(["--mode", if phase == Some(OPEN) { "open" } else { "write" }])
        .args(["--plant", &o.plant])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped());
    if let Some((_, s, skip)) = &step {
        c.args(["--stop-at", &format!("{s}:{skip}")]);
    }
    let started = Instant::now();
    let spawned = c.spawn();
    let mut child = Child(
        spawned.map_err(|e| format!("tool: starting a child: {e}"))?,
        None,
    );
    child.1 = child.0.stdin.take();
    if o.plant == "show-child" {
        println!("child {}", child.0.id());
    }
    let mut pipe = child.0.stdout.take().ok_or("tool: no pipe")?;
    let (tx, rx) = mpsc::channel();
    let reader = thread::spawn(move || {
        let mut b = [0; 16];
        while pipe.read_exact(&mut b).is_ok() {
            if tx.send(Report::decode(&b)).is_err() {
                return;
            }
        }
    });

    let delay = min + Duration::from_nanos(rng.below((max.saturating_sub(min)).as_nanos() as u64));
    // An aimed kill waits for its step, as long as the longest delay.
    let mut deadline = started + if step.is_some() { max } else { delay };
    if o.plant == "lost-checkpoint" {
        // However slow the build: until the checkpoint is made.
        deadline = started + Duration::from_secs(30);
    }
    let mut reports = Vec::new();
    let mut opened = false;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        match rx.recv_timeout(left) {
            Ok(Some(r)) => {
                reports.push(r);
                match r {
                    Report::Opened => {
                        opened = true;
                        tally.slowest_open = tally.slowest_open.max(started.elapsed());
                    }
                    Report::Stopped => {
                        // The other threads go on for a moment.
                        thread::sleep(Duration::from_micros(rng.below(5000)));
                        break;
                    }
                    _ => {}
                }
            }
            Ok(None) => return Err("tool: a report that makes no sense".into()),
            Err(RecvTimeoutError::Timeout) => {
                // A child that never gets its store open would pass as one
                // killed during its open.
                if step.is_some() && !opened && started.elapsed() < Duration::from_secs(60) {
                    deadline = Instant::now() + Duration::from_millis(500);
                } else if step.is_some() && !opened {
                    return Err("hang: the open takes more than 60 s".into());
                } else {
                    break;
                }
            }
            // It ended by itself; its exit status says so below.
            Err(RecvTimeoutError::Disconnected) => break,
        }
    }
    let status = child
        .kill()
        .map_err(|e| format!("tool: killing the child: {e}"))?;
    if status.signal() != Some(9) {
        return Err(format!("store error: the child ended by itself, {status}"));
    }
    for r in rx {
        reports.push(r.ok_or("tool: a report that makes no sense")?);
    }
    if reader.join().is_err() {
        return Err("tool: the reader panicked".into());
    }

    let mut under_way = [false; PHASES.len()];
    let mut before_checkpoint = None;
    let mut checkpoint = None;
    let mut stopped = false;
    for r in reports {
        match r {
            Report::Acked(w, n) => {
                let w = usize::from(w);
                if n != known.done[w] + 1 {
                    return Err(format!("tool: write {n} after {}", known.done[w]));
                }
                known.apply(m, w);
                tally.acked += 1;
            }
            Report::Begin(p) => {
                under_way[usize::from(p)] = true;
                if usize::from(p) == CHECKPOINT {
                    before_checkpoint = Some(known.keys.iter().map(|s| version_of(*s)).collect());
                    checkpoint = Some(false);
                }
            }
            Report::End(p) => {
                under_way[usize::from(p)] = false;
                if usize::from(p) == CHECKPOINT {
                    checkpoint = Some(true);
                }
            }
            Report::Removing => checkpoint = None,
            Report::Stopped => stopped = true,
            Report::Opened => {}
        }
    }
    tally.synced_children += u64::from(sync);
    for (n, on) in tally.during.iter_mut().zip(under_way) {
        *n += u64::from(on);
    }
    match step {
        // An open-only child also stops, once it is open.
        Some((p, s, _)) if stopped && (p != OPEN || under_way[OPEN]) => {
            *tally.steps.entry(s).or_default() += 1;
        }
        Some(_) => tally.aimed_missed += 1,
        None => {}
    }
    check_checkpoint(o, m, known, tally, before_checkpoint, checkpoint)
}

/// The checkpoint a killed child left. `made`: it was reported as made
/// (`Some(true)`), under way (`Some(false)`), or being deleted or never begun
/// (`None`). `lo` is what was acknowledged before the call.
fn check_checkpoint(
    o: &Opts,
    m: &Model,
    known: &Known,
    tally: &mut Tally,
    lo: Option<Vec<u32>>,
    made: Option<bool>,
) -> Found {
    let dir = o.dir.join("checkpoint");
    let gone = |d: &Path| match std::fs::remove_dir_all(d) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => {
            Err(format!("tool: removing the checkpoint: {e}"))
        }
        _ => Ok(()),
    };
    let (Some(made), Some(lo)) = (made, lo) else {
        return gone(&dir);
    };
    let tables = std::fs::read_dir(&dir).is_ok_and(|d| {
        d.flatten()
            .any(|e| e.path().extension().is_some_and(|x| x == "gtb"))
    });
    // "absent, empty, refused by Db::open, or complete"; one with no table
    // may open as an empty store.
    if !made && !tables {
        return gone(&dir);
    }
    if o.plant == "lost-checkpoint" {
        // Planted: what a checkpoint that was not durable would look like.
        let _ = std::fs::remove_file(dir.join("CURRENT"));
    }
    match Db::open(Arc::new(StdFs), &dir, Options::default()) {
        Err(Error::Corruption(_) | Error::InvalidArgument(_)) if !made => {
            tally.checkpoints_refused += 1;
        }
        Err(e) => return Err(format!("checkpoint differs: it does not open: {e}")),
        Ok(db) => {
            let mut view = View::with_bounds(lo, known.bounds(m).1);
            match check_all(m, &mut view, &db, true) {
                Ok(_) => {}
                Err(ScanError::Check(v)) => return Err(format!("checkpoint differs: {v}")),
                Err(ScanError::Store(e)) => return Err(format!("checkpoint differs: {e}")),
            }
            clean(&db, "the checkpoint")?;
            db.close()
                .map_err(|e| format!("store error: closing the checkpoint: {e}"))?;
            tally.checkpoints_whole += 1;
        }
    }
    gone(&dir)
}

fn clean(db: &Db, what: &str) -> Found {
    let r = db
        .verify()
        .map_err(|e| format!("store error: verify of {what}: {e}"))?;
    if !r.is_clean() || !r.bad.is_empty() {
        return Err(format!(
            "dirty verify: {} problems in {what}, first {:?}",
            r.problems_total,
            r.problems.first()
        ));
    }
    Ok(())
}

/// Opens the store after a kill and checks what is promised (module docs).
fn check_store(o: &Opts, m: &Model, known: &mut Known, tally: &mut Tally, rng: &mut Rng) -> Found {
    let store = o.dir.join("store");
    let open = |read_only: bool| {
        let mut opts = Options::default();
        opts.read_only = read_only;
        Db::open(Arc::new(StdFs), &store, opts).map_err(|e| format!("does not open: {e}"))
    };
    let check = |db: &Db| {
        known.check(m, db).map_err(|e| match e {
            ScanError::Check(v) => v.to_string(),
            ScanError::Store(e) => format!("store error: reading: {e}"),
        })
    };
    // Now and then first as it is, with nothing recovered on disk yet.
    let mut first = None;
    if store.join("LOCK").exists() && rng.permille(200) {
        match open(true) {
            Ok(db) => {
                first = Some(check(&db)?);
                db.close().map_err(|e| format!("store error: close: {e}"))?;
            }
            // A first open cut short has no store yet, which only a
            // read-write open can make.
            Err(e) if known.done != [0; WRITERS] => return Err(e),
            Err(_) => {}
        }
    }
    let db = open(false)?;
    let r = db.recovery_report();
    if !r.damaged_wal.is_empty() {
        return Err(format!(
            "damaged log: the open set aside {:?}",
            r.damaged_wal
        ));
    }
    let there = check(&db)?;
    if first.is_some_and(|f| f != there) {
        return Err(format!(
            "two opens differ: {first:?} read-only, then {there:?}"
        ));
    }
    if o.plant == "table-bit" {
        db.flush().map_err(|e| format!("tool: {e}"))?;
        match crate::flip_table_bit(&store) {
            Ok(_) => {}
            // Killed before its first write: no table to damage yet.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(format!("tool: {e}")),
        }
    }
    clean(&db, "the store")?;
    if let Some(e) = db.background_error() {
        return Err(format!("background error: {e}"));
    }
    db.close().map_err(|e| format!("store error: close: {e}"))?;
    for (w, there) in there.into_iter().enumerate() {
        if there {
            known.apply(m, w);
            tally.unreported_there += 1;
        } else {
            tally.unreported_absent += 1;
        }
    }
    tally.checks += 1;
    // The store is proved whole without them.
    if let Ok(d) = std::fs::read_dir(store.join("lost")) {
        for e in d.flatten() {
            tally.lost_files += 1;
            tally.lost_bytes += e.metadata().map_or(0, |m| m.len());
            std::fs::remove_file(e.path()).map_err(|e| format!("tool: {e}"))?;
        }
    }
    Ok(())
}
