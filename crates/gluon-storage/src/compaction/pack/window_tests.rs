//! The encode-ahead window: what a packer writes, holds and lets go of when
//! encode workers do the work.
//!
//! - The tables are those of the job thread, for any number of workers, cut
//!   anywhere, also when two jobs share the workers or the workers stop midway.
//! - The window stays inside `threads × ENCODE_WINDOW_TERM`.
//! - A worker's failure fails the job, and only that job.
//! - A job that ends early leaves nothing behind: no task, no charge.

use super::*;
use crate::compress::EncodeFault;
use crate::fs::{Fs, SimFs};
use crate::page::ObjectIdentity;
use crate::table2::Table2Options;

type Entry = (Vec<u8>, Kind, Vec<u8>);

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as usize
    }

    /// `n` bytes of words, which pack, and of 64 phrases, which a dictionary
    /// helps with.
    fn text(&mut self, n: usize) -> Vec<u8> {
        const WORDS: [&[u8]; 8] = [
            b"river ",
            b"stone ",
            b"cloud ",
            b"meadow ",
            b"harbour ",
            b"lantern ",
            b"seven ",
            b"at ",
        ];
        let mut v = Vec::with_capacity(n + 24);
        while v.len() < n {
            if self.next().is_multiple_of(5) {
                let mut phrase = Lcg((self.next() % 64) as u64);
                v.extend((0..24).map(|_| b'a' + (phrase.next() % 26) as u8));
            } else {
                v.extend_from_slice(WORDS[self.next() % 8]);
            }
        }
        v.truncate(n);
        v
    }

    /// `n` bytes that do not pack.
    fn noise(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

fn key(i: usize) -> Vec<u8> {
    format!("k{i:08}").into_bytes()
}

/// About 14 MB: sizes around the floor `min`, the largest candidates and the
/// smallest values too large for one, tombstones, runs of tiny entries, keys
/// of the largest size, and runs of noise long enough for skip mode.
fn mixed(min: usize) -> Vec<Entry> {
    let mut r = Lcg(0xEB);
    let mut out: Vec<Entry> = Vec::new();
    for round in 0..4 {
        for i in 0..1_200 {
            let n = match i % 12 {
                0 => min - 1,
                1 => min,
                2 => min + 1,
                3 => 0,
                4..=7 => 300,
                8 | 9 => 2_800,
                _ => 1 + r.next() % 4_000,
            };
            let mut k = key(out.len());
            if i % 100 == 0 {
                k.resize(crate::key::MAX_KEY_LEN, b'x');
            }
            if i % 50 == 3 {
                out.push((k, Kind::Tombstone, Vec::new()));
            } else {
                out.push((k, Kind::Value, r.text(n)));
            }
        }
        for n in [MAX_RAW_LEN, 33_000, 33_000, MAX_RAW_LEN + 1, 65_000, 700] {
            let mut k = key(out.len());
            k.resize(crate::key::MAX_KEY_LEN, b'x');
            out.push((k, Kind::Value, r.text(n)));
        }
        out.push((key(out.len()), Kind::Value, r.noise(MAX_RAW_LEN)));
        // Tiny entries behind one candidate.
        for _ in 0..1_500 {
            out.push((key(out.len()), Kind::Value, r.text(round)));
        }
        // Noise with a value that packs now and then.
        for i in 0..3_000 {
            let v = if i % 40 == 39 {
                r.text(600)
            } else {
                r.noise(600)
            };
            out.push((key(out.len()), Kind::Value, v));
        }
    }
    out
}

fn sized(n: usize, count: usize) -> Vec<Entry> {
    let mut r = Lcg(n as u64);
    (0..count)
        .map(|i| {
            let mut k = key(i);
            if n == MAX_RAW_LEN {
                k.resize(crate::key::MAX_KEY_LEN, b'x');
            }
            // Every other value just over what the gate takes: the largest
            // results.
            let mut v = r.noise(n * 3 / 4 * (i % 2));
            v.resize(n, b'z');
            (k, Kind::Value, v)
        })
        .collect()
}

fn pool(threads: usize) -> Option<Arc<EncodePool>> {
    (threads > 0).then(|| Arc::new(EncodePool::start(threads).unwrap()))
}

fn ledger() -> Arc<Ledger> {
    let o = crate::Options::legacy_runs();
    Arc::new(Ledger::new(budget::Limits::of(&o).unwrap()))
}

fn background(l: &Ledger) -> u64 {
    l.live().1
}

struct Job {
    fs: Arc<dyn Fs>,
    ledger: Arc<Ledger>,
    cfg: Encode,
    tables: u64,
}

impl Job {
    fn new(dictionaries: bool, min: usize, pool: Option<Arc<EncodePool>>) -> Job {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(std::path::Path::new("/t")).unwrap();
        Job {
            fs,
            ledger: ledger(),
            cfg: Encode {
                dictionaries,
                min_value_bytes: min,
                target: TargetSize::Stored(64 << 20),
                pool,
            },
            tables: 0,
        }
    }

    fn path(n: u64) -> std::path::PathBuf {
        std::path::PathBuf::from(format!("/t/{n}.gtb"))
    }

    fn open(&mut self) -> (Table2Builder<FileSink>, Packer) {
        self.tables += 1;
        let sink = FileSink::create(&self.fs, &Job::path(self.tables)).unwrap();
        let id = ObjectIdentity {
            store_uuid: [7; 16],
            origin_shard: 0,
            object_id: self.tables,
            nonce: 9,
        };
        (
            Table2Builder::new(sink, Table2Options::default(), id).unwrap(),
            Packer::new(self.cfg.clone(), &self.ledger),
        )
    }

    /// Writes `entries` into tables cut at `cut` stored bytes; `at(i)` runs
    /// before entry `i`.
    fn write(mut self, entries: &[Entry], cut: u64, mut at: impl FnMut(usize)) -> Written {
        let mut w = Written::default();
        let (mut b, mut p) = self.open();
        for (i, (k, kind, v)) in entries.iter().enumerate() {
            at(i);
            let seq = i as u64 + 1;
            p.push(&mut b, k, seq, seq, *kind, v).unwrap();
            w.skipped |= p.gate.skip();
            w.dictionary |= p.dict.is_some();
            if i + 1 < entries.len() && p.reaches(&mut b, cut, 0).unwrap() {
                w.end(&mut p, &mut b);
                drop(p);
                b.finish().unwrap();
                (b, p) = self.open();
            }
        }
        w.end(&mut p, &mut b);
        drop(p);
        b.finish().unwrap();
        assert_eq!(background(&self.ledger), 0, "every charge released");
        w.charged_peak = self.ledger.background_peak();
        w.tables = (1..=self.tables)
            .map(|n| self.fs.read_all(&Job::path(n)).unwrap())
            .collect();
        w
    }
}

#[derive(Default)]
struct Written {
    tables: Vec<Vec<u8>>,
    window_peak: usize,
    charged_peak: u64,
    skipped: bool,
    dictionary: bool,
}

impl Written {
    fn end(&mut self, p: &mut Packer, b: &mut Table2Builder<FileSink>) {
        p.finish(b).unwrap();
        assert_eq!(p.committed_window(), 0, "nothing left in the window");
        self.window_peak = self
            .window_peak
            .max(p.window.as_ref().map_or(0, |w| w.peak));
    }
}

impl Packer {
    /// The raw size of the entries the window still holds.
    fn committed_window(&self) -> u64 {
        self.window.as_ref().map_or(0, |w| w.est)
    }
}

const CUT: u64 = 2_400_000;

/// The tables of 1, 2 and 4 workers are those of the job thread: with and
/// without dictionaries, at two floors, cut several times.
#[test]
fn tables_do_not_depend_on_the_encode_threads() {
    // With dictionaries a table outlives its prefix, so that the window is used.
    for (dictionaries, min, cut) in [(false, 64, CUT), (false, 128, CUT), (true, 128, 2 * CUT)] {
        let entries = mixed(min);
        let want = Job::new(dictionaries, min, None).write(&entries, cut, |_| {});
        assert!(want.skipped, "fixture: no skip mode");
        assert_eq!(want.dictionary, dictionaries, "fixture: a dictionary");
        assert!(want.tables.len() >= 2, "fixture: {}", want.tables.len());
        for threads in [1, 2, 4] {
            let got = Job::new(dictionaries, min, pool(threads)).write(&entries, cut, |_| {});
            assert!(
                got.tables == want.tables,
                "dictionaries {dictionaries}, floor {min}, {threads} threads"
            );
        }
    }
}

/// Two jobs that share the workers write what each writes alone.
#[test]
fn two_jobs_share_the_workers() {
    let entries = mixed(128);
    let want = Job::new(false, 128, None).write(&entries, CUT, |_| {});
    let shared = pool(1);
    let run = || {
        let got = Job::new(false, 128, shared.clone()).write(&entries, CUT, |_| {});
        got.tables == want.tables
    };
    let (a, b) = std::thread::scope(|s| {
        let other = s.spawn(run);
        (run(), other.join().unwrap())
    });
    assert!(a && b);
}

/// The window stays inside its term, results and spare buffers included, and
/// so does what is charged (with the job's own encoder).
#[test]
fn the_window_stays_inside_its_term() {
    for threads in [1usize, 4, 16] {
        for n in [129, 300, 2_800, MAX_RAW_LEN] {
            let raw = threads * compress::ENCODE_WINDOW_BYTES + (2 << 20);
            let entries = sized(n, raw / n);
            let run = Job::new(false, 128, pool(threads)).write(&entries, u64::MAX, |_| {});
            let term = threads as u64 * compress::ENCODE_WINDOW_TERM;
            eprintln!(
                "{threads} threads, {n} B values: window {} B, charged {} B, term {term} B",
                run.window_peak, run.charged_peak
            );
            assert!(run.window_peak > 0 && run.window_peak as u64 <= term);
            assert!(run.charged_peak >= run.window_peak as u64);
            assert!(run.charged_peak <= term + compress::ENCODER_CONTEXT_BYTES);
        }
    }
}

/// A worker that panics, or cannot make its encoder, fails the job. The job
/// does not hang, takes nothing more, and the workers serve the next one.
#[test]
fn a_failed_worker_fails_only_its_job() {
    let entries = mixed(128);
    let want = Job::new(false, 128, None).write(&entries, CUT, |_| {});
    for fault in [EncodeFault::Panic, EncodeFault::NoEncoder] {
        for threads in [1, 3] {
            let pool = pool(threads).unwrap();
            let mut job = Job::new(false, 128, Some(Arc::clone(&pool)));
            let (mut b, mut p) = job.open();
            let mut failed = false;
            for (i, (k, kind, v)) in entries.iter().enumerate() {
                if i == 2_000 {
                    pool.plant(fault);
                }
                let seq = i as u64 + 1;
                if p.push(&mut b, k, seq, seq, *kind, v).is_err() {
                    failed = true;
                    break;
                }
            }
            assert!(failed, "{fault:?}: the job went on");
            // Entries are missing now: the table must not be completed.
            assert!(p.push(&mut b, b"z", 1, 1, Kind::Value, b"v").is_err());
            assert!(p.reaches(&mut b, 1, 0).is_err());
            assert!(p.finish(&mut b).is_err(), "{fault:?}: the table ended");
            drop(p);
            assert_eq!(background(&job.ledger), 0);
            let next = Job::new(false, 128, Some(pool)).write(&entries, CUT, |_| {});
            assert!(next.tables == want.tables, "{fault:?}: the next job");
        }
    }
}

/// Workers that stop midway, with work queued, are joined; the job goes on by
/// itself and writes the same tables.
#[test]
fn a_shutdown_midway_changes_no_byte() {
    let entries = mixed(128);
    let want = Job::new(false, 128, None).write(&entries, CUT, |_| {});
    for stop in [0, 700, 5_555] {
        let pool = pool(2).unwrap();
        let stopper = Arc::clone(&pool);
        let got = Job::new(false, 128, Some(pool)).write(&entries, CUT, |i| {
            if i == stop {
                stopper.shutdown();
            }
        });
        assert!(got.tables == want.tables, "stopped at entry {stop}");
    }
}

/// A job dropped with work queued takes it back: once the packer is gone no
/// worker holds any of it, and nothing is charged.
#[test]
fn a_dropped_job_leaves_nothing_with_the_workers() {
    let mut r = Lcg(5);
    let dict = Arc::new(TableEncDict::from_bytes(&r.text(20_000)).unwrap());
    let pool = pool(1).unwrap();
    for _ in 0..20 {
        let mut job = Job::new(false, 128, Some(Arc::clone(&pool)));
        let (mut b, mut p) = job.open();
        p.dict = Some(Arc::clone(&dict));
        for i in 0..70 {
            let v = r.text(2_800);
            p.push(&mut b, &key(i), 1, 1, Kind::Value, &v).unwrap();
        }
        assert!(Arc::strong_count(&dict) > 1);
        drop(p);
        assert_eq!(Arc::strong_count(&dict), 1, "a worker still has a task");
        assert_eq!(background(&job.ledger), 0);
    }
}
