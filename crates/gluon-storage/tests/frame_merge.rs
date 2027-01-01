//! Merges: every read against a model
//! after merges on all levels, what the outputs look like, and the memory a merge
//! holds. `src/db/frame_merge_tests.rs` has the cases that need the store's
//! insides, `compact_all_crash.rs` the power losses.

mod bg_util;
mod frame_store_util;
mod mem2_util;

use std::path::Path;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use bg_util::HookFs;
use frame_store_util::{
    DIR, Fault, Model, Store, cut, frames_in, key as row_key, mix, mixed_len, options, value,
};
use gluon_storage::budget::reserve_terms;
use gluon_storage::compress::{Codec, CompressionOptions};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, StdFs};
use gluon_storage::{Db, IterOptions, Options, Snapshot};
use mem2_util::{Scratch, check_job, heap, mib, noise};

#[global_allocator]
static ALLOC: heap::Counting = heap::Counting;

/// The heap is the process's: one test at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The length of a row's value.
type Len = fn(u64) -> usize;

/// All read forms against `m`; keys are `row_key(0..n)`.
fn check(db: &Db, m: &Model, n: u64, ctx: &str) {
    let keys: Vec<_> = (0..n).map(row_key).collect();
    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let many = db.multi_get(&refs).unwrap();
    let mut part = Vec::new();
    for (i, (k, v)) in keys.iter().zip(many).enumerate() {
        let want = m.get(k);
        assert!(v.as_ref() == want, "{ctx}: multi_get {i}");
        assert!(db.get(k).unwrap().as_ref() == want, "{ctx}: get {i}");
        let len = want.map_or(0, Vec::len);
        let at = (mix(i as u64) % (len as u64 + 1)) as usize;
        part.clear();
        let got = db.get_part(k, at, 5_000, &mut part).unwrap();
        assert_eq!(got, want.map(Vec::len), "{ctx}: part of {i}");
        let want = want.map_or(&[][..], |v| cut(v, at, 5_000));
        assert!(part == want, "{ctx}: part of {i} from {at}");
    }
    scans(db, m, None, ctx);
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek_to_first().unwrap();
    for (k, v) in m {
        assert!(it.key() == Some(&k[..]), "{ctx}: forward");
        assert!(it.value() == Some(&v[..]), "{ctx}: forward {k:?}");
        it.next().unwrap();
    }
    assert!(!it.valid(), "{ctx}");
    it.seek_to_last().unwrap();
    for (k, v) in m.iter().rev() {
        assert!(it.key() == Some(&k[..]), "{ctx}: reverse");
        assert!(it.value() == Some(&v[..]), "{ctx}: reverse {k:?}");
        it.prev().unwrap();
    }
    assert!(!it.valid(), "{ctx}");
}

fn scans(db: &Db, m: &Model, at: Option<&Snapshot>, ctx: &str) {
    let scan = |from: &[u8], n| match at {
        Some(s) => db.scan_at(s, from, None, n).unwrap(),
        None => db.scan(from, None, n).unwrap(),
    };
    let all = scan(b"", usize::MAX);
    assert_eq!(all.len(), m.len(), "{ctx}: scan");
    for ((k, v), (mk, mv)) in all.iter().zip(m) {
        assert!(k == mk && v == mv, "{ctx}: scan {mk:?}");
    }
    let from = row_key(700);
    let some = scan(&from, 20);
    let want: Vec<_> = m.range(from..).take(20).collect();
    assert_eq!(some.len(), want.len(), "{ctx}: short scan");
    for ((k, v), (mk, mv)) in some.iter().zip(want) {
        assert!(k == mk && v == mv, "{ctx}: short scan {mk:?}");
    }
}

/// Small tables and level targets, so that the data spreads over many tables of
/// several levels.
fn small(cache: u64) -> Options {
    let mut o = options(cache);
    o.table_bytes = 1 << 20;
    o.level_base_bytes = 2 << 20;
    o.level_multiplier = 3;
    o
}

/// Writes a round of rows, deletes and a range delete over keys below `2 * n`.
fn round(db: &Db, m: &mut Model, r: u64, n: u64) {
    for j in 0..n {
        let z = mix(r << 32 | j);
        let k = row_key(z % (2 * n));
        if z >> 40 & 7 == 0 {
            db.delete(&k).unwrap();
            m.remove(&k);
        } else {
            let v = value(z, mixed_len(z));
            db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
    }
    let (from, to) = (row_key(r * 97 % n), row_key(r * 97 % n + n / 16));
    db.delete_range(&from, Some(&to)).unwrap();
    m.retain(|k, _| *k < from || *k >= to);
    // One row inside the range deleted last.
    let v = value(r, 3_000);
    db.put(&from, &v).unwrap();
    m.insert(from, v);
}

/// Rounds of writes with a merge after each, snapshots held over some, then
/// everything into one level, and a reopen.
#[test]
fn merges_on_every_level_keep_every_read() {
    let _one = serial();
    const N: u64 = 700;
    for (cache, codec) in [(8 << 20, true), (0, true), (8 << 20, false)] {
        let mut o = small(cache);
        if !codec {
            o.compression = CompressionOptions::off();
        }
        let s = Store::with(o.clone());
        let (mut m, mut snaps) = (Model::new(), Vec::new());
        let mut deep = 0;
        for r in 0..6 {
            let ctx = format!("cache {cache}, codec {codec}, round {r}");
            round(&s.db, &mut m, r, N);
            s.db.flush().unwrap();
            if r % 2 == 1 {
                snaps.push((s.db.snapshot(), m.clone()));
            }
            // The same keys again above the snapshot.
            round(&s.db, &mut m, r + 100, N);
            s.db.flush().unwrap();
            s.db.compact().unwrap();
            deep = deep.max(s.db.shape().tables.iter().filter(|n| **n > 0).count());
            check(&s.db, &m, 2 * N, &ctx);
            for (snap, m) in &snaps {
                scans(&s.db, m, Some(snap), &ctx);
            }
            if r == 3 {
                snaps.remove(0);
            }
        }
        assert!(deep >= 2, "fixture: {deep} levels");
        s.db.compact_all().unwrap();
        for (snap, m) in &snaps {
            scans(&s.db, m, Some(snap), "after compact_all");
        }
        check(&s.db, &m, 2 * N, "after compact_all");
        snaps.clear();
        s.db.compact_all().unwrap();
        let s = s.reopen(o);
        let shape = s.db.shape();
        assert_eq!(shape.tables.iter().filter(|n| **n > 0).count(), 1);
        check(&s.db, &m, 2 * N, "opened again");
        // One version of each key is left.
        let entries: usize = tables(&s.fs.inner, Path::new(DIR))
            .iter()
            .map(|t| rows(t))
            .sum();
        assert_eq!(entries, m.len());
        s.db.close().unwrap();
    }
}

/// The bytes of each table file.
fn tables(fs: &dyn Fs, dir: &Path) -> Vec<Vec<u8>> {
    let mut names = fs.list(dir).unwrap();
    names.retain(|n| n.ends_with(".gtb"));
    names.sort_unstable();
    let read = |n: &String| {
        let f = fs.open(&dir.join(n)).unwrap();
        let mut b = vec![0; f.len() as usize];
        f.read_exact_at(0, &mut b).unwrap();
        b
    };
    names.iter().map(read).collect()
}

fn rows(table: &[u8]) -> usize {
    frames_in(table).iter().map(|f| f.rows as usize).sum()
}

/// Merges over a reopen, and a settled store: nothing is written again.
#[test]
fn a_store_settles_after_a_merge_of_everything() {
    let _one = serial();
    for cache in [0, 8 << 20] {
        let s = Store::with(small(cache));
        let mut m = Model::new();
        round(&s.db, &mut m, 1, 700);
        s.db.flush().unwrap();
        s.db.compact().unwrap();
        let s = s.reopen(small(cache));
        round(&s.db, &mut m, 2, 700);
        s.db.flush().unwrap();
        let tables = s.db.shape().tables;
        assert!(tables[0] > 0 && tables[1..].iter().any(|n| *n > 0));
        check(&s.db, &m, 1_400, "two levels");
        s.db.compact_all().unwrap();
        check(&s.db, &m, 1_400, "merged");
        let written = |s: &Store| s.db.stats().background.compactions_total().bytes_written;
        let before = written(&s);
        s.db.compact_all().unwrap();
        assert_eq!(written(&s), before);
        s.db.close().unwrap();
    }
}

/// Outputs end at `table_bytes`, also when the rows pack well, and a table is no
/// larger than one of a flush would be for the same rows. The bytes do not depend on
/// the encode threads.
#[test]
fn outputs_end_at_the_size_of_a_table() {
    let _one = serial();
    let shapes: [(&str, Len); 3] = [
        ("small", |_| 100),
        ("half pages", |_| 2_100),
        ("mixed", |i| mixed_len(i).min(70_000)),
    ];
    for (name, len) in shapes {
        let mut first: Option<Vec<Vec<u8>>> = None;
        for threads in [0, 1, 4] {
            // Only a store on real files with threads has a pool of encoders.
            let scratch = Scratch::new("frame-merge-size");
            let fs: Arc<dyn Fs> = Arc::new(StdFs);
            let mut o = small(0);
            o.level_base_bytes = 1 << 30;
            if threads > 0 {
                o.compression.threads = threads;
                o.background = Background::Threads;
            }
            let db = Db::open(Arc::clone(&fs), &scratch.db(), o).unwrap();
            let total = 12 << 20;
            let (mut i, mut bytes, mut flushed) = (0, 0, false);
            while bytes < total {
                // Overlapping tables: a merge and no move.
                let v = value(i, len(i));
                bytes += v.len();
                db.put(&row_key(i * 7_919 % 1_000_003), &v).unwrap();
                i += 1;
                if !flushed && bytes > total / 2 {
                    db.flush().unwrap();
                    flushed = true;
                }
            }
            db.flush().unwrap();
            db.compact().unwrap();
            let t = tables(&*fs, &scratch.db());
            db.close().unwrap();
            let sizes: Vec<_> = t.iter().map(Vec::len).collect();
            println!("{name}, {threads} threads: {sizes:?}");
            assert!(t.len() > 3, "{name}: {sizes:?}");
            for size in &sizes[..sizes.len() - 1] {
                // The last row, the filter, index, dictionary and footer come on top.
                let most = (1 << 20) + (1 << 18);
                assert!((900 << 10..most).contains(size), "{name}: {sizes:?}");
            }
            // The store's identity differs, and with it the checksums: the shape of the
            // tables is what must be the same.
            match &first {
                None => first = Some(t),
                Some(f) => {
                    assert_eq!(f.len(), t.len(), "{name}, {threads} threads");
                    for (a, b) in f.iter().zip(&t) {
                        assert_eq!((a.len(), rows(a)), (b.len(), rows(b)), "{name}");
                    }
                }
            }
        }
    }
}

/// An output whose first rows pack well and whose later ones do not ends there too, at
/// the same row with any number of encode threads.
#[test]
fn an_output_ends_at_the_size_of_a_table_when_later_rows_pack_worse() {
    let _one = serial();
    let (easy, rows_in) = (2_000, 22_000);
    let mut first = None;
    for threads in [0, 1, 4] {
        let scratch = Scratch::new("frame-merge-worse");
        let fs: Arc<dyn Fs> = Arc::new(StdFs);
        let mut o = small(0);
        o.level_base_bytes = 1 << 30;
        if threads > 0 {
            o.compression.threads = threads;
            o.background = Background::Threads;
        }
        let db = Db::open(Arc::clone(&fs), &scratch.db(), o).unwrap();
        for half in 0..2 {
            for i in (half..rows_in).step_by(2) {
                let v = match i < easy {
                    true => vec![b'a'; 1_000],
                    false => value(2 * i, 1_000),
                };
                db.put(&row_key(i), &v).unwrap();
            }
            db.flush().unwrap();
        }
        db.compact().unwrap();
        let t = tables(&*fs, &scratch.db());
        db.close().unwrap();
        let shape: Vec<_> = t.iter().map(|t| (t.len(), rows(t))).collect();
        println!("{threads} threads: {shape:?}");
        assert_eq!(shape.iter().map(|t| t.1 as u64).sum::<u64>(), rows_in);
        for (size, _) in &shape[..shape.len() - 1] {
            let most = (1 << 20) + (1 << 18);
            assert!((900 << 10..=most).contains(size), "{shape:?}");
        }
        assert_eq!(first.get_or_insert_with(|| shape.clone()), &shape);
    }
}

/// A value that cannot be read while its row is written: the merge names its input,
/// removes its outputs and leaves the store as it was.
#[test]
fn a_damaged_long_value_isolates_its_table() {
    let _one = serial();
    let s = Store::with(small(0));
    let mut m = Model::new();
    // Values that pass a step, so a later read of one is the first to fail.
    for i in 0..6 {
        let v = value(2 * i, 900_000);
        s.db.put(&row_key(i), &v).unwrap();
        m.insert(row_key(i), v);
    }
    s.db.flush().unwrap();
    let s = s.reopen(small(0));
    s.db.put(&row_key(100), b"other").unwrap();
    s.db.flush().unwrap();
    let files = s.fs.inner.list(Path::new(DIR)).unwrap();
    s.fault(Some((800, Fault::Damage)));
    let e = s.db.compact_all().unwrap_err();
    s.fault(None);
    assert!(
        matches!(e, gluon_storage::Error::Corruption { .. }),
        "{e:?}"
    );
    assert_eq!(s.db.bad_tables().len(), 1, "{e}");
    assert!(s.db.background_error().is_none());
    let after = s.fs.inner.list(Path::new(DIR)).unwrap();
    assert_eq!(after, files);
    assert!(s.db.get(&row_key(5)).unwrap().as_ref() == m.get(&row_key(5)));
    s.db.put(b"k", b"v").unwrap();
}

/// What a merge charges and what it holds on the heap stay within its part of the
/// reserve, with long values, small rows and dictionaries.
#[test]
fn a_merge_of_frames_fits_its_reserve() {
    let _one = serial();
    let long: Len = |i| match i % 40 {
        0 => 20 << 20,
        i => 100_000 + 40_000 * i as usize,
    };
    let runs: [(&str, bool, u64, Len); 4] = [
        ("long values", true, 80, long),
        ("long values, no codec", false, 80, long),
        ("small rows", true, 300_000, |_| 100),
        ("mixed", true, 12_000, |i| mixed_len(i) + 1),
    ];
    for (name, codec, n, len) in runs {
        let ctx = name;
        let dir = Scratch::new("frame-merge");
        let fs = HookFs::new(Arc::new(StdFs));
        let mut o = mem2_util::opts();
        o.l0_compaction_trigger = 100;
        o.l0_stop_trigger = 100;
        o.memtable_bytes = 32 << 20;
        o.memory_budget = 512 << 20;
        // So that it has a pool of encoders.
        o.background = Background::Threads;
        o.compaction_threads = 1;
        if codec {
            o.compression = CompressionOptions::default();
            assert_ne!(o.compression.codec, Codec::None);
        }
        let db = mem2_util::open(&fs, &dir.db(), &o);
        let row = |i: u64| match name {
            "small rows" | "mixed" => value(i | 1, len(i)),
            _ => noise(i, len(i)),
        };
        for i in 0..n {
            db.put(&row_key(i * 7_919 % n), &row(i)).unwrap();
            if db.memory_usage().memtables.live > 30 << 20 {
                db.flush().unwrap();
            }
        }
        db.flush().unwrap();
        mem2_util::close(db, ctx);
        let db = mem2_util::open(&fs, &dir.db(), &o);
        assert!(db.shape().tables[0] > 1, "fixture: {:?}", db.shape());
        let term = reserve_terms(&o).1;
        let (base, meta) = (heap::live(), db.memory_usage().metadata.live);
        heap::reset_peak();
        check_job(&fs, &db, term, ctx, Db::compact_all);
        let peak = (heap::peak() - base) as u64;
        let kept = db.memory_usage().metadata.live.saturating_sub(meta);
        println!("{ctx}: heap {:.1} MiB of {:.1}", mib(peak), mib(term));
        // The outputs' index and filter belong to the metadata share.
        assert!(peak <= term + kept + (1 << 20), "{ctx}: {peak} of {term}");
        for i in (0..n).step_by(n as usize / 40) {
            let got = db.get(&row_key(i * 7_919 % n)).unwrap();
            assert!(got == Some(row(i)), "{ctx}: {i}");
        }
        mem2_util::close(db, ctx);
    }
}

/// The outputs of a merge are far smaller than the span that shares a dictionary: each
/// holds the one of the output before it while it collects its first rows, and that
/// fits the reserve of the job too.
#[test]
fn a_merge_into_small_outputs_fits_its_reserve() {
    let _one = serial();
    let ctx = "small outputs";
    let dir = Scratch::new("frame-merge-small");
    let fs = HookFs::new(Arc::new(StdFs));
    let mut o = mem2_util::opts();
    o.l0_compaction_trigger = 100;
    o.l0_stop_trigger = 100;
    o.memtable_bytes = 32 << 20;
    o.table_bytes = 2 << 20;
    o.memory_budget = 512 << 20;
    // So that it has a pool of encoders.
    o.background = Background::Threads;
    o.compaction_threads = 1;
    o.compression = CompressionOptions::default();
    let n = 12_000;
    let row = |i: u64| value(i | 1, mixed_len(i) + 1);
    let db = mem2_util::open(&fs, &dir.db(), &o);
    for i in 0..n {
        db.put(&row_key(i * 7_919 % n), &row(i)).unwrap();
        if db.memory_usage().memtables.live > 30 << 20 {
            db.flush().unwrap();
        }
    }
    db.flush().unwrap();
    mem2_util::close(db, ctx);
    let db = mem2_util::open(&fs, &dir.db(), &o);
    assert!(db.shape().tables[0] > 1, "fixture: {:?}", db.shape());
    let term = reserve_terms(&o).1;
    let (base, meta) = (heap::live(), db.memory_usage().metadata.live);
    heap::reset_peak();
    check_job(&fs, &db, term, ctx, Db::compact_all);
    let peak = (heap::peak() - base) as u64;
    let kept = db.memory_usage().metadata.live.saturating_sub(meta);
    println!("{ctx}: heap {:.1} MiB of {:.1}", mib(peak), mib(term));
    let tables: usize = db.shape().tables.iter().sum();
    assert!(tables > 4, "fixture: {:?}", db.shape());
    // The outputs' index and filter belong to the metadata share.
    assert!(peak <= term + kept + (1 << 20), "{ctx}: {peak} of {term}");
    for i in 0..n {
        let got = db.get(&row_key(i * 7_919 % n)).unwrap();
        assert!(got == Some(row(i)), "{ctx}: {i}");
    }
    mem2_util::close(db, ctx);
}
