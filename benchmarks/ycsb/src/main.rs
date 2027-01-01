//! The YCSB core workloads A to F on Gluon and on RocksDB: one process, one store, one run. The rules are
//! those of the official Java program (names of its classes in brackets); README.md lists what differs.
//! `run.py` makes these calls; WORK is its folder for the files `keys` and `ops`:
//!
//! `gluon-ycsb prep ROWS WORK`                                       writes `keys`: the order of the loaded keys
//! `gluon-ycsb draw WORKLOAD ROWS WARM TIMED SEED WORK`              writes `ops`: the operations, the same for all engines
//! `gluon-ycsb load ENGINE SIZES ROWS WORK STORE`                    all rows in the order of their numbers, then one full merge
//! `gluon-ycsb run ENGINE SIZES ROWS WORK STORE THREADS CHECK`       warm-up and timed part of `ops`; CHECK: timed or check
//!
//! ENGINE is gluon, gluon-plain, rocksdb-lz4, rocksdb-zstd or rocksdb-plain (plain: without compression).
//! SIZES are the MiB of memtable, table and first level, and the number of background threads: 64,64,256,4.
//!
//! Row `j` has the key "user" + fnvhash64(j) in decimal digits; rows are inserted in the order of `j`, so the
//! keys come in random order, and new rows of D and E have the next numbers. A value is ten fields as the
//! RocksDB binding of YCSB writes them. An update reads the row, changes one field and writes the row.
mod check;
mod engine;
mod ops;
mod rocks;
mod rows;
mod system;
use check::{Bytes, Eye, Model, Truth, Valid, text};
use engine::{Engine, Session, Sizes, open_gluon, open_rocks};
use ops::{Data, KINDS, Kind::*, List, Op};
use rows::{FIELD, ROW, WRITTEN, field, fields, key_of, row};
use std::io::Write;
use std::sync::Barrier;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::time::Instant;
use system::{cpu, drop_from_cache, peak_memory};

/// How many insertions are done, without a gap: a read of the latest row counts back from there, as
/// YCSB's counter of acknowledged insertions.
struct Done {
    upto: AtomicUsize,
    from: usize,
    each: Vec<AtomicBool>,
}
impl Done {
    #[inline]
    fn add(&self, j: usize) {
        // SeqCst: of two threads that end neighbours at the same time one sees both.
        self.each[j - self.from].store(true, SeqCst);
        loop {
            let a = self.upto.load(SeqCst);
            if a - self.from >= self.each.len() || !self.each[a - self.from].load(SeqCst) {
                return;
            }
            let _ = self.upto.compare_exchange(a, a + 1, SeqCst, SeqCst);
        }
    }
}

/// One thread's room for a row and for a new field.
struct Room(Vec<u8>, [u8; FIELD]);
#[inline]
fn do_op<S: Session, E: Eye>(done: &Done, s: &mut S, i: usize, op: Op, e: &mut E, room: &mut Room) {
    let (kind, Room(whole, new)) = (op.kind(), room);
    let j = match kind {
        Latest => done.upto.load(SeqCst).saturating_sub(1 + op.key() as usize) as u32,
        _ => op.key(),
    };
    let key = key_of(j);
    match kind {
        Read | Latest => {
            e.start(&key, 1, true);
            s.get(&key, |v| e.row(&key, v));
            e.end();
        }
        Scan => {
            e.start(&key, op.len(), false);
            s.scan(&key, op.len(), &mut |k, v| e.row(k, v));
            e.end();
        }
        Insert => {
            row(WRITTEN + i as u64, whole);
            s.put(&key, whole);
            e.wrote(j, None, i);
            done.add(j as usize);
        }
        Update | Rmw => {
            // `doTransactionReadModifyWrite` reads the row and calls `update`; `update` of the RocksDB binding
            // reads the row, takes it apart, changes the field and puts the whole row.
            let f = op.field();
            field(WRITTEN + i as u64, f, new);
            for last in if kind == Rmw { 0..2 } else { 1..2 } {
                e.start(&key, 1, true);
                s.get(&key, |v| {
                    e.row(&key, v);
                    if last == 1 {
                        whole.clear();
                        whole.extend_from_slice(v);
                    }
                });
                e.end();
            }
            let mut at = 0..0;
            fields(whole, |g, x| {
                if g == f {
                    at = x
                }
            });
            whole[at].copy_from_slice(new);
            s.put(&key, whole);
            e.wrote(j, Some(f), i);
        }
    }
}
/// Counts of times, 64 steps for each power of two: at most 1.6% too low.
#[derive(Clone)]
struct Times(Vec<u32>);
impl Times {
    fn add(&mut self, ns: u64) {
        let e = 63 - (ns | 64).leading_zeros() as u64;
        let at = if ns < 64 {
            ns
        } else {
            (e - 5) * 64 + (ns >> (e - 6)) - 64
        };
        self.0[(at as usize).min(2559)] += 1;
    }
    /// The time that this share of the operations did not reach.
    fn at(&self, share: f64) -> u64 {
        let all: u64 = self.0.iter().map(|&x| x as u64).sum();
        let mut left = (all as f64 * share) as u64;
        for (i, &c) in self.0.iter().enumerate() {
            let i = i as u64;
            if left < c as u64 {
                return if i < 64 {
                    i
                } else {
                    (64 + i % 64) << (i / 64 - 1)
                };
            }
            left -= c as u64;
        }
        0
    }
}
/// Every eighth operation is timed, with two looks at the clock.
const TIMED: usize = 8;
#[derive(Default)]
struct Counts {
    reads: AtomicU64,
    read_bytes: AtomicU64,
    rows: AtomicU64,
    sum: AtomicU64,
}
/// A run: engine, rows, operations, folder of the store, threads, and whether it is a check.
struct Job<'a> {
    name: &'a str,
    d: &'a Data,
    l: &'a List,
    dir: &'a str,
    threads: usize,
    check: bool,
}
fn run<G: Engine, E: Eye>(g: G, job: &Job, eye: impl Fn() -> E + Sync) {
    let &Job {
        name,
        d,
        l,
        dir,
        threads,
        check,
    } = job;
    let done = Done {
        upto: d.n.into(),
        from: d.n,
        each: (0..l.inserts).map(|_| false.into()).collect(),
    };
    let next = [AtomicUsize::new(0), AtomicUsize::new(l.warm)];
    let bar = Barrier::new(threads + 1);
    let total = Counts::default();
    let mut hist = vec![Times(vec![0; 2560]); 6];
    let mut secs = 0.0f64;
    let (mut c0, mut w0) = (0.0, 0);
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                let (next, bar, done, g, eye, total) = (&next, &bar, &done, &g, &eye, &total);
                sc.spawn(move || {
                    let (mut s, mut e, mut room) = (
                        g.session(),
                        eye(),
                        Room(Vec::with_capacity(2 * ROW), [0; FIELD]),
                    );
                    let mut hist = vec![Times(vec![0; 2560]); 6];
                    let mut before = (0, 0);
                    let mut seen = (0, 0);
                    for (phase, end) in [l.warm, l.ops.len()].into_iter().enumerate() {
                        if phase == 1 {
                            before = s.reads();
                            seen = e.seen();
                            bar.wait();
                            bar.wait();
                        }
                        loop {
                            let a = next[phase].fetch_add(64, Relaxed);
                            if a >= end {
                                break;
                            }
                            #[allow(clippy::needless_range_loop)]
                            // `i` is also the number of the operation.
                            for i in a..(a + 64).min(end) {
                                let op = Op(l.ops[i]);
                                if i % TIMED == 0 && phase == 1 {
                                    let t = Instant::now();
                                    do_op(done, &mut s, i, op, &mut e, &mut room);
                                    hist[op.kind() as usize].add(t.elapsed().as_nanos() as u64);
                                } else {
                                    do_op(done, &mut s, i, op, &mut e, &mut room);
                                }
                            }
                        }
                    }
                    let end = Instant::now();
                    let (r, x) = (s.reads(), e.seen());
                    total.reads.fetch_add(r.0 - before.0, Relaxed);
                    total.read_bytes.fetch_add(r.1 - before.1, Relaxed);
                    total.rows.fetch_add(x.0 - seen.0, Relaxed);
                    total.sum.fetch_add(x.1, Relaxed);
                    (end, hist)
                })
            })
            .collect();
        bar.wait();
        (c0, w0) = (cpu(), g.written());
        let start = Instant::now();
        bar.wait();
        for h in hs {
            let (end, times) = h.join().unwrap();
            secs = secs.max((end - start).as_secs_f64());
            for (a, b) in hist.iter_mut().zip(times) {
                a.0.iter_mut().zip(b.0).for_each(|(x, y)| *x += y);
            }
        }
    });
    let (c, w) = (cpu() - c0, g.written() - w0);
    // Memtable and merges are finished: not timed, but in the peak of the memory and in the size on disk.
    let t = Instant::now();
    g.settle();
    let settle = t.elapsed().as_secs_f64();
    let n = l.ops.len() - l.warm;
    let per = |x: f64| x / n as f64;
    let mut late = String::new();
    for k in KINDS
        .iter()
        .filter(|&&k| hist[k as usize].0.iter().any(|&x| x > 0))
    {
        let h = &hist[*k as usize];
        late += &format!("\t{k:?}_p50_ns={}\t{k:?}_p99_ns={}", h.at(0.5), h.at(0.99));
    }
    println!(
        "RUN\t{name}\tthreads={threads}\tops={n}\ts={secs:.4}\tops_s={:.0}\tcpu_us={:.3}\trows={}\treads={:.4}\tread_B={:.0}\twritten_B={w}\tsettle_s={settle:.3}\tpeak_B={}\t{}{late}",
        n as f64 / secs,
        per(c * 1e6),
        total.rows.load(Relaxed),
        per(total.reads.load(Relaxed) as f64),
        per(total.read_bytes.load(Relaxed) as f64),
        peak_memory(),
        on_disk(dir)
    );
    std::hint::black_box(total.sum.load(Relaxed));
    assert!(done.upto.load(SeqCst) == d.n + l.inserts);
    whole(&g, job);
    if check {
        g.check_codec(); // Now also of the tables that the run has written.
    }
    g.end();
}
/// The whole store after the run: every key in order, none missing, with the last value of each field (one
/// thread) or one of those written; a row that was updated is not the loaded one.
fn whole<G: Engine>(g: &G, job: &Job) {
    let t = &Truth::new(job.d, job.l);
    std::thread::scope(|sc| {
        for want in t.order.chunks(t.order.len().div_ceil(8)) {
            sc.spawn(move || {
                let mut s = g.session();
                let mut z = 0;
                let right = |z: usize, k: &[u8], v: &[u8]| {
                    let (wk, j) = want[z];
                    assert!(
                        k == &*wk,
                        "after the run: key {} for {}",
                        text(k),
                        text(&wk)
                    );
                    if job.threads == 1 {
                        t.last(j, k, v)
                    } else {
                        t.some(j, k, v, !t.of(j).1.is_empty())
                    }
                };
                s.scan(&want[0].0, want.len(), &mut |k, v| {
                    right(z, k, v);
                    z += 1;
                });
                assert!(z == want.len(), "after the run: {z} rows of {}", want.len());
                if job.check {
                    for (z, x) in want.iter().enumerate() {
                        let mut there = false;
                        s.get(&x.0, |v| {
                            right(z, &x.0, v);
                            there = true;
                        });
                        assert!(there, "after the run: no key {}", text(&x.0));
                    }
                }
            });
        }
    });
}
fn load<G: Engine>(name: &str, g: G, d: &Data, dir: &str) {
    let t = Instant::now();
    let (mut j, mut vals) = (0, vec![vec![]; 100]);
    while j < d.n {
        for (z, v) in vals.iter_mut().enumerate() {
            row((j + z) as u64, v);
        }
        let rows: Vec<_> = (j..(j + 100).min(d.n))
            .zip(&vals)
            .map(|(j, v)| (key_of(j as u32), &v[..]))
            .collect();
        g.put_all(&rows);
        j += rows.len();
    }
    g.settle();
    g.full_merge();
    let levels = g.levels();
    assert!(levels == [d.n as u64], "not merged: {levels:?}");
    let secs = t.elapsed().as_secs_f64();
    g.end();
    println!(
        "LOAD\t{name}\trows={}\ts={secs:.3}\tpeak_B={}\t{}",
        d.n,
        peak_memory(),
        on_disk(dir)
    );
}
fn go<G: Engine>(g: G, job: &Job) {
    g.check_codec();
    if !job.check {
        return run(g, job, || Bytes::new(job.d));
    }
    if job.threads == 1 {
        run(g, job, || Model::new(job.d.n));
    } else {
        let t = Truth::new(job.d, job.l);
        run(g, job, || Valid::new(&t));
    }
}
fn is_table(p: &str) -> bool {
    p.ends_with(".gtb") || p.ends_with(".sst")
}
fn files(dir: &str) -> Vec<(String, u64)> {
    let list = std::fs::read_dir(dir).unwrap().filter_map(|e| {
        let e = e.unwrap();
        // An engine may delete an old file while the folder is listed.
        match e.metadata() {
            Ok(m) => m
                .is_file()
                .then(|| (e.path().to_str().unwrap().to_string(), m.len())),
            Err(x) if x.kind() == std::io::ErrorKind::NotFound => None,
            Err(x) => panic!("{:?}: {x}", e.path()),
        }
    });
    list.collect()
}
/// Bytes of the tables, and of all files.
fn on_disk(dir: &str) -> String {
    let f = files(dir);
    let tables: u64 = f.iter().filter(|x| is_table(&x.0)).map(|x| x.1).sum();
    format!(
        "table_B={tables}\tdisk_B={}",
        f.iter().map(|x| x.1).sum::<u64>()
    )
}
fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let a: Vec<&str> = a.iter().map(|x| &**x).collect();
    let int = |x: &str| x.parse::<usize>().unwrap();
    // A panic of one thread ends the process; else the others would wait at the barrier for ever.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |i| {
        hook(i);
        std::io::stdout().flush().ok();
        // SAFETY: ends the process at once, without the destructors that other threads could still need.
        unsafe { libc::_exit(101) }
    }));
    match a[..] {
        ["prep", n, work] => ops::prep(int(n), work),
        ["draw", w, n, warm, timed, seed, work] => {
            ops::draw(int(n), w, int(warm), int(timed), int(seed) as u64, work)
        }
        ["load", name, sizes, n, work, dir] => {
            let (d, s) = (Data::open(int(n), work), Sizes::parse(sizes));
            std::fs::create_dir_all(dir).unwrap();
            assert!(files(dir).is_empty(), "{dir} holds a store");
            match name.split_once('-') {
                Some(("rocksdb", codec)) => load(name, open_rocks(codec, dir, &s), &d, dir),
                _ => load(name, open_gluon(name == "gluon", dir, &s), &d, dir),
            }
        }
        ["run", name, sizes, n, work, dir, threads, check] => {
            let (d, s) = (Data::open(int(n), work), Sizes::parse(sizes));
            let left: usize = files(dir)
                .iter()
                .filter(|f| is_table(&f.0))
                .map(|f| drop_from_cache(&f.0))
                .sum();
            assert!(
                left == 0,
                "{left} bytes of the tables stay in the system's cache"
            );
            let l = ops::list(&d, work);
            let job = Job {
                name,
                d: &d,
                l: &l,
                dir,
                threads: int(threads),
                check: check == "check",
            };
            match name.split_once('-') {
                Some(("rocksdb", codec)) => go(open_rocks(codec, dir, &s), &job),
                _ => go(open_gluon(name == "gluon", dir, &s), &job),
            }
        }
        _ => panic!("see the top of main.rs: {a:?}"),
    }
}
