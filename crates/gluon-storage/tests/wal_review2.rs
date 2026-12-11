//! Slice 001, review round 2 (decisions 14 and 15 in
//! `the design notes`): a failed sync, then a reopen, then a
//! power loss.
//!
//! After a failed fsync, Linux (and `SimFs`, decision 13c) keeps the lost
//! pages readable, and a later fsync returns `Ok` without persisting them.
//! Recovery can therefore read records that no sync will ever make durable.
//! `seal_recovered` must rewrite the tail into a fresh file, sync it, rename
//! it over the tail and sync `wal/`, so that what recovery returned is
//! durable when it returns.
//!
//! Seeds: `GLUON_CRASH_SEEDS` sets the count (default 200), and
//! `GLUON_CRASH_SEED=n` replays one seed.

use std::env;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gluon_storage::fs::{CrashKind, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::key::Seq;
use gluon_storage::wal::{Recovered, WalWriter, recover, seal_recovered, segment_path};

type Rec = (Seq, Vec<u8>);

fn store() -> &'static Path {
    Path::new("/db")
}

fn wal_dir() -> PathBuf {
    segment_path(store(), 1).parent().unwrap().to_path_buf()
}

fn dynfs(fs: &SimFs) -> Arc<dyn Fs> {
    Arc::new(fs.clone())
}

/// A file system with the store and `wal/` directories durable.
fn new_fs() -> SimFs {
    let fs = SimFs::new();
    fs.create_dir_all(&wal_dir()).unwrap();
    let mut d = wal_dir();
    while d.pop() {
        fs.sync_dir(&d).unwrap();
    }
    fs
}

fn put_varint(b: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        b.push((v as u8) | 0x80);
        v >>= 7;
    }
    b.push(v as u8);
}

/// A one-op batch whose value is `n` bytes.
fn bulky(tag: u8, n: usize) -> Vec<u8> {
    let mut b = 1u32.to_le_bytes().to_vec();
    b.extend_from_slice(&[1, 0, 1]);
    put_varint(&mut b, n as u64);
    b.push(tag);
    b.resize(b.len() + n, tag);
    b
}

/// A batch of 1 to 3 puts; some values span several 512-byte sectors.
fn rand_body(rng: &mut SimRng) -> Vec<u8> {
    let ops = 1 + rng.below(3) as u32;
    let mut b = ops.to_le_bytes().to_vec();
    for _ in 0..ops {
        let klen = rng.below(16) as usize;
        let vlen = if rng.chance(1, 5) {
            512 + rng.below(2500)
        } else {
            rng.below(60)
        } as usize;
        b.extend_from_slice(&[1, 0]);
        put_varint(&mut b, klen as u64);
        put_varint(&mut b, vlen as u64);
        for _ in 0..klen + vlen {
            b.push(rng.next_u64() as u8);
        }
    }
    b
}

fn op_count(body: &[u8]) -> u64 {
    u64::from(u32::from_le_bytes(body[..4].try_into().unwrap()))
}

fn seqs(rs: &[Rec]) -> Vec<Seq> {
    rs.iter().map(|r| r.0).collect()
}

fn recover_ok(fs: &SimFs, ctx: &str) -> Recovered {
    recover(&dynfs(fs), store(), 1).unwrap_or_else(|e| panic!("{ctx}: recover failed: {e}"))
}

fn seeds() -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_CRASH_SEED") {
        return vec![s.trim().parse().expect("GLUON_CRASH_SEED must be a u64")];
    }
    let n = env::var("GLUON_CRASH_SEEDS")
        .ok()
        .map(|s| {
            s.trim()
                .parse::<u64>()
                .expect("GLUON_CRASH_SEEDS must be a u64")
        })
        .unwrap_or(200);
    (0..n).collect()
}

fn for_each_seed(test: &str, f: impl Fn(u64)) {
    for seed in seeds() {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_default();
            panic!("{test}: seed {seed} failed (replay with GLUON_CRASH_SEED={seed}): {msg}");
        }
    }
}

// ---------------------------------------------------------------------------
// The reviewer's scenario.
// ---------------------------------------------------------------------------

/// Segment 1 holds seq 1 (synced, acknowledged) and seq 2, whose sync failed.
/// The writer is dropped and the store reopened, on the same file system or
/// on a process-crash image. Returns that file system and its recovery,
/// which still sees seq 2 in the page cache.
fn failed_sync_then_reopen(via_image: bool, seed: u64) -> (SimFs, Recovered) {
    let fs = new_fs();
    let mut w = WalWriter::create(&dynfs(&fs), store(), 1, 0, 0, 1).unwrap();
    w.append(1, &bulky(1, 100)).unwrap();
    w.sync().unwrap(); // seq 1 acknowledged
    w.append(2, &bulky(2, 2000)).unwrap();
    fs.set_fail_syncs(true);
    assert!(w.sync().is_err()); // seq 2 not acknowledged; its pages are lost
    fs.set_fail_syncs(false);
    drop(w);
    let fs = if via_image {
        fs.crash(CrashKind::Process, &mut SimRng::new(seed))
    } else {
        fs
    };
    let r = recover_ok(&fs, "reopen");
    assert_eq!(seqs(&r.records), vec![1, 2], "the page cache is readable");
    assert_eq!(r.tail.map(|t| t.0), Some(1));
    (fs, r)
}

/// Review round 2, HIGH: failed sync, reopen, seal, a new segment with an
/// acknowledged record, power loss. Everything the first recovery returned,
/// and the acknowledged record after it, must survive.
#[test]
fn failed_sync_then_reopen_then_power_loss() {
    for via_image in [false, true] {
        for seed in 0..64u64 {
            let ctx = format!("via image {via_image}, seed {seed}");
            let (fs, r1) = failed_sync_then_reopen(via_image, seed);
            let (tn, tend) = r1.tail.unwrap();
            seal_recovered(&dynfs(&fs), store(), (tn, tend)).unwrap();
            let mut w2 = WalWriter::create(&dynfs(&fs), store(), 2, tn, tend, 3).unwrap();
            w2.append(3, &bulky(3, 50)).unwrap();
            w2.sync().unwrap(); // seq 3 acknowledged

            let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
            let r2 = recover_ok(&img, &ctx);
            assert_eq!(seqs(&r2.records), vec![1, 2, 3], "{ctx}");
            assert_eq!(r2.chain, vec![1, 2], "{ctx}");
        }
    }
}

/// The same, with the power lost right after `seal_recovered` returns:
/// what it sealed is durable by then, with nothing else to sync it.
///
/// Review round 3, L2: this is the test for the seal's final `sync_dir`
/// (step 4 of decision 14). The test above cannot see it, because the next
/// `create` syncs `wal/` anyway. Without step 4 the rename is lost under
/// some power loss here, and recovery returns the old tail without seq 2.
#[test]
fn failed_sync_then_reopen_then_seal_then_power_loss() {
    for via_image in [false, true] {
        for seed in 0..64u64 {
            let ctx = format!("via image {via_image}, seed {seed}");
            let (fs, r1) = failed_sync_then_reopen(via_image, seed);
            seal_recovered(&dynfs(&fs), store(), r1.tail.unwrap()).unwrap();
            let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
            let r2 = recover_ok(&img, &ctx);
            assert_eq!(r2.records, r1.records, "{ctx}");
            assert_eq!(r2.tail, r1.tail, "{ctx}");
            // Only `*.log` files are segments: no stray `*.seal` is left.
            let names = img.list(&wal_dir()).unwrap();
            assert_eq!(names, vec![format!("{:016x}.log", 1)], "{ctx}");
        }
    }
}

/// Review round 3, M1: the tail's pages that a failed sync lost are evicted
/// between `recover` and `seal_recovered`, so the seal re-reads a shorter
/// tail than recovery returned. `SimFs` has no eviction; a power-loss image
/// of the same state stands in for the evicted view (the lost pages read as
/// zeros there).
///
/// The seal must not seal a tail that ends anywhere but where `recover`
/// said: if it did, the successor's `prev_end` (recovery's end) would point
/// past the sealed tail, and the next recovery would be `Corruption` with
/// the records the first recovery returned gone. So it fails, writes
/// nothing, and a fresh recovery of the evicted view seals cleanly.
#[test]
fn seal_after_eviction_never_breaks_the_chain() {
    for via_image in [false, true] {
        for seed in 0..64u64 {
            let ctx = format!("via image {via_image}, seed {seed}");
            let (fs, r1) = failed_sync_then_reopen(via_image, seed);
            let (tn, tend) = r1.tail.unwrap();
            let evicted = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
            let before = evicted.list(&wal_dir()).unwrap();
            match seal_recovered(&dynfs(&evicted), store(), (tn, tend)) {
                Err(_) => {}
                Ok(end) => {
                    // Whatever the seal did, the engine now builds on
                    // recovery's end. Nothing recovery returned may be lost.
                    let mut w2 = WalWriter::create(&dynfs(&evicted), store(), 2, tn, tend, 3)
                        .unwrap_or_else(|e| panic!("{ctx}: create: {e}"));
                    w2.append(3, &bulky(3, 50)).unwrap();
                    w2.sync().unwrap();
                    let r2 = recover(&dynfs(&evicted), store(), 1).unwrap_or_else(|e| {
                        panic!("{ctx}: sealed to {end}, recovery said {tend}: {e}")
                    });
                    assert_eq!(seqs(&r2.records), vec![1, 2, 3], "{ctx}");
                    continue;
                }
            }
            // The failed seal changed nothing, and reopening seals cleanly.
            assert_eq!(evicted.list(&wal_dir()).unwrap(), before, "{ctx}");
            let r = recover_ok(&evicted, &ctx);
            assert_eq!(seqs(&r.records), vec![1], "{ctx}: seq 2 was never durable");
            let (n, end) = r.tail.unwrap();
            assert_eq!(
                seal_recovered(&dynfs(&evicted), store(), (n, end)).unwrap(),
                end,
                "{ctx}"
            );
            let again = evicted.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
            assert_eq!(recover_ok(&again, &ctx).records, r.records, "{ctx}");
        }
    }
}

// ---------------------------------------------------------------------------
// A power cut at every operation of `seal_recovered`.
// ---------------------------------------------------------------------------

/// Cuts power after every number of operations inside `seal_recovered`, then
/// takes power-loss images (one of them after a process crash first).
/// Recovery always succeeds with a prefix of what the first recovery
/// returned that holds the acknowledged seq 1; once the seal has returned
/// `Ok`, it is exactly what the first recovery returned. A seal retried on a
/// cut image (with its stray `*.seal` file) succeeds and is durable too.
#[test]
fn power_cut_at_every_op_of_seal() {
    for via_image in [false, true] {
        let mut finished = false;
        for k in 0..64u64 {
            let (fs, r1) = failed_sync_then_reopen(via_image, k);
            fs.cut_power_after(k);
            let sealed = seal_recovered(&dynfs(&fs), store(), r1.tail.unwrap()).is_ok();
            let mut rng = SimRng::new(0x5EA1 ^ k);
            for i in 0..24 {
                let ctx = format!("via image {via_image}, cut after {k} ops, image {i}");
                let img = if i == 0 {
                    fs.crash(CrashKind::Process, &mut rng)
                        .crash(CrashKind::PowerLoss, &mut rng)
                } else {
                    fs.crash(CrashKind::PowerLoss, &mut rng)
                };
                let r = recover_ok(&img, &ctx);
                let got = seqs(&r.records);
                if sealed {
                    assert_eq!(r.records, r1.records, "{ctx}: sealed, then lost records");
                } else {
                    assert!(
                        got == [1] || got == [1, 2],
                        "{ctx}: got seqs {got:?}, sealed {:?}",
                        seqs(&r1.records)
                    );
                }
                if i == 1 && !sealed {
                    // Reopen the cut image and seal again.
                    seal_recovered(&dynfs(&img), store(), r.tail.unwrap())
                        .unwrap_or_else(|e| panic!("{ctx}: second seal: {e}"));
                    let again = img.crash(CrashKind::PowerLoss, &mut rng);
                    let r3 = recover_ok(&again, &ctx);
                    assert_eq!(r3.records, r.records, "{ctx}: second seal lost records");
                }
            }
            if sealed {
                finished = true;
                break;
            }
        }
        assert!(finished, "seal never finished");
    }
}

// ---------------------------------------------------------------------------
// Seeded crash cycles with injected sync failures.
// ---------------------------------------------------------------------------

/// Which file sync, counted from when it is set, fails next: `Some(0)` is the
/// next one. Shared by every [`FailNth`] of a run.
type SyncPlan = Arc<Mutex<Option<u64>>>;

/// A `SimFs` whose files fail the sync that `plan` picks, through
/// `SimFs::set_fail_syncs`, so the failure has the model's EIO semantics
/// (decision 13c). Every other sync goes through unchanged.
#[derive(Debug, Clone)]
struct FailNth {
    inner: SimFs,
    plan: SyncPlan,
}

fn fail_nth(fs: &SimFs, plan: &SyncPlan) -> Arc<dyn Fs> {
    Arc::new(FailNth {
        inner: fs.clone(),
        plan: Arc::clone(plan),
    })
}

#[derive(Debug)]
struct FailNthFile {
    inner: Box<dyn WritableFile>,
    fs: FailNth,
}

impl WritableFile for FailNthFile {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.inner.append(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        let fail = {
            let mut plan = self.fs.plan.lock().unwrap();
            match *plan {
                Some(0) => {
                    *plan = None;
                    true
                }
                Some(n) => {
                    *plan = Some(n - 1);
                    false
                }
                None => false,
            }
        };
        if !fail {
            return self.inner.sync();
        }
        self.fs.inner.set_fail_syncs(true);
        let r = self.inner.sync();
        self.fs.inner.set_fail_syncs(false);
        r
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for FailNth {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        Ok(Box::new(FailNthFile {
            inner: self.inner.create(path)?,
            fs: self.clone(),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

/// What one life of the log attempted and what it was told is durable.
#[derive(Default)]
struct Life {
    attempted: Vec<Rec>,
    acked: usize,
}

/// Recovered records must be `durable` (what the previous recovery returned
/// and sealed) followed by a prefix of this life's attempts that holds every
/// acknowledged one.
fn check_prefix(ctx: &str, got: &[Rec], durable: &[Rec], life: &Life) {
    assert!(
        got.len() >= durable.len() && got[..durable.len()] == *durable,
        "{ctx}: an earlier, sealed recovery returned seqs {:?}, now got {:?}",
        seqs(durable),
        seqs(got),
    );
    let new = &got[durable.len()..];
    assert!(
        new.len() <= life.attempted.len() && *new == life.attempted[..new.len()],
        "{ctx}: recovered {:?} after the durable {}, attempted {:?}",
        seqs(new),
        durable.len(),
        seqs(&life.attempted),
    );
    assert!(
        new.len() >= life.acked,
        "{ctx}: lost acknowledged records: {} of {} (attempted {:?}, got {:?})",
        new.len(),
        life.acked,
        seqs(&life.attempted),
        seqs(new),
    );
}

/// Random appends, syncs and rollovers; some syncs and rollovers fail with an
/// injected I/O error, which poisons the writer and ends the life. `w`
/// writes through a [`FailNth`] over `fs` that follows `plan`.
fn drive(
    w: &mut WalWriter,
    fs: &SimFs,
    plan: &SyncPlan,
    rng: &mut SimRng,
    counter: &mut u64,
    mut seq: Seq,
    life: &mut Life,
) {
    for _ in 0..5 + rng.below(30) {
        match rng.below(12) {
            0..=6 => {
                let r = (seq, rand_body(rng));
                seq += op_count(&r.1);
                life.attempted.push(r.clone());
                if w.append(r.0, &r.1).is_err() {
                    return;
                }
            }
            7 | 8 => {
                if w.sync().is_err() {
                    return;
                }
                life.acked = life.attempted.len();
            }
            9 => {
                *counter += 1;
                if w.rollover(*counter, seq).is_err() {
                    return;
                }
                life.acked = life.attempted.len();
            }
            10 => {
                fs.set_fail_syncs(true);
                let r = w.sync();
                fs.set_fail_syncs(false);
                assert!(r.is_err(), "an injected sync failure was not reported");
                return;
            }
            _ => {
                // Review round 3, L1: the failure lands inside rollover's
                // `create`, in the new segment's header sync (rollover's
                // second sync; its first syncs the current segment).
                *counter += 1;
                *plan.lock().unwrap() = Some(1);
                let r = w.rollover(*counter, seq);
                let unspent = plan.lock().unwrap().take();
                if fs.is_powered_off() {
                    return; // a scheduled power cut came first
                }
                assert!(r.is_err(), "an injected rollover failure was not reported");
                assert_eq!(unspent, None, "the injected failure missed the header sync");
                assert!(
                    fs.exists(&segment_path(store(), *counter)),
                    "the header sync failed, but segment {} does not exist",
                    *counter
                );
                return;
            }
        }
    }
}

/// Lives of the log with injected sync failures. Each life opens a new
/// segment after the sealed tail (or fails to, with an injected failure),
/// runs a random workload with maybe a power cut, and ends in one of: a
/// reopen on the same file system, a process crash, or a power loss. After
/// each reopen the tail is sealed; sometimes the power then fails at once.
fn eio_cycles(seed: u64, cycles: usize) {
    let mut rng = SimRng::new(seed);
    let mut fs = new_fs();
    let plan = SyncPlan::default();
    let mut first = Some(WalWriter::create(&fail_nth(&fs, &plan), store(), 1, 0, 0, 1).unwrap());
    let mut counter = 1;
    let mut next_seq: Seq = 1;
    let mut durable: Vec<Rec> = Vec::new();
    let mut tail: Option<(u64, u64)> = None;
    for cycle in 0..cycles {
        let mut life = Life::default();
        if rng.chance(1, 3) {
            fs.cut_power_after(rng.below(60));
        }
        let writer = match first.take() {
            Some(w) => Some(w),
            None => {
                let (prev, prev_end) = tail.expect("a tail");
                counter += 1;
                let fail = rng.chance(1, 8);
                fs.set_fail_syncs(fail);
                let w = WalWriter::create(
                    &fail_nth(&fs, &plan),
                    store(),
                    counter,
                    prev,
                    prev_end,
                    next_seq,
                );
                fs.set_fail_syncs(false);
                assert!(
                    !(fail && w.is_ok()),
                    "an injected create failure was not reported"
                );
                w.ok()
            }
        };
        if let Some(mut w) = writer {
            drive(
                &mut w,
                &fs,
                &plan,
                &mut rng,
                &mut counter,
                next_seq,
                &mut life,
            );
        }
        fs.cut_power_after(u64::MAX); // cancel a cut that did not happen

        let restart = if fs.is_powered_off() {
            1 + rng.below(2)
        } else {
            rng.below(3)
        };
        let (img, how) = match restart {
            0 => (fs.clone(), "reopen"),
            1 => (fs.crash(CrashKind::Process, &mut rng), "process crash"),
            _ => (fs.crash(CrashKind::PowerLoss, &mut rng), "power loss"),
        };
        let ctx = format!("cycle {cycle} ({how})");
        let r = recover_ok(&img, &ctx);
        check_prefix(&ctx, &r.records, &durable, &life);
        let t = r.tail.unwrap_or_else(|| panic!("{ctx}: no tail"));
        seal_recovered(&dynfs(&img), store(), t).unwrap_or_else(|e| panic!("{ctx}: seal: {e}"));
        durable = r.records;
        tail = r.tail;
        next_seq = r.max_seq + 1;

        let img = if rng.chance(1, 4) {
            // Power lost right after the seal: it is durable on its own.
            let img2 = img.crash(CrashKind::PowerLoss, &mut rng);
            let r2 = recover_ok(&img2, &format!("{ctx}, power loss after the seal"));
            assert!(
                r2.records == durable && r2.tail == tail,
                "{ctx}: power loss after the seal: got seqs {:?} tail {:?}, sealed {:?} tail {:?}",
                seqs(&r2.records),
                r2.tail,
                seqs(&durable),
                tail
            );
            seal_recovered(&dynfs(&img2), store(), r2.tail.unwrap()).unwrap();
            img2
        } else {
            img
        };
        fs = img;
    }
}

#[test]
fn injected_sync_failures_never_lose_sealed_records() {
    for_each_seed("injected_sync_failures_never_lose_sealed_records", |seed| {
        eio_cycles(seed.wrapping_add(3 << 32), 6);
    });
}
