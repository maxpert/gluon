//! Slice 007, added by the implementer: the `sample` converter behind
//! `scripts/profile`, and the command line end to end at a tiny size.
//! (The red tests in `harness.rs` and `threaded.rs` are untouched.)

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

use gluon_bench::profile::{
    demangle, fold_sample_output, lock_wait, parse_folded, top_self_frames,
};
use gluon_bench::record::RunRecord;

const SAMPLE: &str = "\
Analysis of sampling gluon-bench (pid 1) every 1 millisecond
----

Call graph:
    10 Thread_1   DispatchQueue_1: com.apple.main-thread  (serial)
    + 10 start  (in dyld) + 6652  [0x1]
    +   10 _pthread_join  (in libsystem_pthread.dylib) + 620  [0x2]
    +     10 __ulock_wait  (in libsystem_kernel.dylib) + 8  [0x3]
    8 Thread_2
    + 8 thread_start  (in libsystem_pthread.dylib) + 8  [0x4]
    +   8 _RNvMs6_NtCs65o5b8hfjSp_13gluon_storage2dbNtB5_2Db3get  (in gluon-bench) + 52  [0x5]  db.rs:1077
    +     5 _RNvMs6_NtCs65o5b8hfjSp_13gluon_storage2dbNtB5_2Db3pin  (in gluon-bench) + 40  [0x6]  db.rs:744
    +     ! 5 __psynch_mutexwait  (in libsystem_kernel.dylib) + 8  [0x7]
    +     1 pread  (in libsystem_kernel.dylib) + 8,4  [0x8]

Total number in stack (recursive counted multiple, when >=5):
        10 start
";

// Slice 057 (§4.1, §4.2). Every pair below is the output of the real
// `rustc_demangle::demangle(sym)` in `{:#}` form (the hash-free alternate
// form): paths in an `impl` print as `<path::Type>::method`, generic
// arguments print as `::<..>`, and a v0 crate disambiguator or a legacy
// `17h<16 hex>E` hash is dropped. The symbols are the ones in saved profiles
// (`the design notes*-sample.txt`, and the gluon-bench
// sample in `SAMPLE` below). Std's lock slow paths and the legacy `_ZN`
// forms are not in any saved raw sample (the saved `folded.txt` files hold
// the old hand-demangled names), so those are built from the same v0 and
// legacy grammar around the std paths the saved folded profiles show
// (`std::sys::sync::rwlock::queue::RwLock::*`).

/// A v0 symbol of an inherent method: `_R Nv M <impl path> <type> <name>`.
/// The type `Db` is a back-reference (`B5_`) to the impl path's crate path.
const V0_DB_GET: &str = "_RNvMs6_NtCs65o5b8hfjSp_13gluon_storage2dbNtB5_2Db3get";
const V0_DB_PIN: &str = "_RNvMs6_NtCs6Pzd6r09snZ_13gluon_storage2dbNtB5_2Db3pin";
/// A v0 generic instantiation: `lock::<Current>`, the argument a back-reference
/// to `gluon_storage::db`; the trailing `B4_` names the instantiating crate.
const V0_GENERIC_LOCK: &str = "_RINvNtCs6Pzd6r09snZ_13gluon_storage2db4lockNtB2_7CurrentEB4_";
/// A v0 trait impl: `_R Nv X <impl> <self type> <trait path> <name>`.
const V0_TRAIT_IMPL: &str = "_RNvXs1_NtCs6Pzd6r09snZ_13gluon_storage5batchNtB5_9BatchIterNtNtNtNtCsaHfKWZq67oM_4core4iter6traits8iterator8Iterator4next";
const V0_TRAIT_IMPL_FS: &str =
    "_RNvXNtNtCs6Pzd6r09snZ_13gluon_storage2fs6std_fsNtB2_11StdWritableNtB4_12WritableFile6append";
/// A v0 closure (`NC`, disambiguator `s_` = 1, empty name) in crate `p2`.
const V0_CLOSURE: &str = "_RNCNvCsgGowBmd3jl3_2p27run_news_0B3_";
const V0_TIMESPEC_NOW: &str = "_RNvMNtNtNtNtCslElat0oqjV8_3std3sys3pal4unix4timeNtB2_8Timespec3now";
/// A v0 generic with nested generic arguments and several back-references.
const V0_RAWVEC_RESERVE: &str = "_RINvNvMs5_NtCsknDr5v74dwp_5alloc7raw_vecINtB8_11RawVecInnerpE7reserve21do_reserve_and_handleNtNtBa_5alloc6GlobalECs6Pzd6r09snZ_13gluon_storage";
/// Real drop glue whose generics mention `MutexGuard` and `Mutex`'s module,
/// but which is not a lock wait.
const V0_DROP_GLUE_MUTEX_GUARD: &str = "_RINvNtCsaHfKWZq67oM_4core3ptr9drop_glueINtNtNtCslElat0oqjV8_3std4sync6poison11PoisonErrorINtNtBE_5mutex10MutexGuardINtNtNtNtBI_11collections4hash3set7HashSetNtNtBI_4path7PathBufEEEECsgGowBmd3jl3_2p2";
/// Std's contended slow paths, v0 (`std::sys::sync::{mutex::futex,
/// rwlock::queue}`).
const V0_MUTEX_LOCK_CONTENDED: &str =
    "_RNvMNtNtNtNtCslElat0oqjV8_3std3sys4sync5mutex5futexNtB2_5Mutex14lock_contended";
const V0_RWLOCK_READ_CONTENDED: &str =
    "_RNvMNtNtNtNtCslElat0oqjV8_3std3sys4sync6rwlock5queueNtB2_6RwLock14read_contended";
const V0_RWLOCK_WRITE_CONTENDED: &str =
    "_RNvMNtNtNtNtCslElat0oqjV8_3std3sys4sync6rwlock5queueNtB2_6RwLock15write_contended";
/// The same slow paths, legacy (`_ZN` ... `17h<hash>E`).
const LEGACY_MUTEX_LOCK_CONTENDED: &str =
    "_ZN3std3sys4sync5mutex5futex5Mutex14lock_contended17h7c1f3e5a9b2d4f68E";
const LEGACY_RWLOCK_READ_CONTENDED: &str =
    "_ZN3std3sys4sync6rwlock5queue6RwLock14read_contended17h7c1f3e5a9b2d4f68E";
const LEGACY_RWLOCK_WRITE_CONTENDED: &str =
    "_ZN3std3sys4sync6rwlock5queue6RwLock15write_contended17h7c1f3e5a9b2d4f68E";
/// Legacy `$LT$`/`$C$` escapes and `..` path separators.
const LEGACY_RAWVEC_RESERVE: &str =
    "_ZN5alloc7raw_vec19RawVec$LT$T$C$A$GT$7reserve21do_reserve_and_handle17h7c1f3e5a9b2d4f68E";
const LEGACY_DROP_IN_PLACE_MUTEX_GUARD: &str = "_ZN4core3ptr90drop_in_place$LT$std..sync..poison..mutex..MutexGuard$LT$alloc..vec..Vec$LT$u8$GT$$GT$$GT$17h7c1f3e5a9b2d4f68E";

// The demangled forms (`{:#}`), also written out as they appear in folded
// profiles.
const DB_GET: &str = "<gluon_storage::db::Db>::get";
const MUTEX_LOCK_CONTENDED: &str = "<std::sys::sync::mutex::futex::Mutex>::lock_contended";
const RWLOCK_READ_CONTENDED: &str = "<std::sys::sync::rwlock::queue::RwLock>::read_contended";
const RWLOCK_WRITE_CONTENDED: &str = "<std::sys::sync::rwlock::queue::RwLock>::write_contended";
const DROP_GLUE_MUTEX_GUARD: &str = "core::ptr::drop_glue::<std::sync::poison::PoisonError<std::sync::poison::mutex::MutexGuard<std::collections::hash::set::HashSet<std::path::PathBuf>>>>";

#[test]
fn demangles_v0_inherent_method_paths() {
    // The old hand demangler printed `gluon_storage::db::Db::get`; the real
    // one prints an inherent method as `<Type>::method`.
    assert_eq!(demangle(V0_DB_GET), DB_GET);
    assert_eq!(demangle(V0_DB_PIN), "<gluon_storage::db::Db>::pin");
    assert_eq!(
        demangle("_RNvMs_NtCs6Pzd6r09snZ_13gluon_storage5tableNtB4_12TableBuilder3add"),
        "<gluon_storage::table::TableBuilder>::add"
    );
    assert_eq!(
        demangle("_RNvMs9_NtCs6Pzd6r09snZ_13gluon_storage8memtableNtB5_8Memtable6insert"),
        "<gluon_storage::memtable::Memtable>::insert"
    );
    assert_eq!(
        demangle("_RNvMNtCs6Pzd6r09snZ_13gluon_storage6codingNtB2_6Reader6varint"),
        "<gluon_storage::coding::Reader>::varint"
    );
    // A free function has no `<..>`.
    assert_eq!(
        demangle("_RNvNtCs6Pzd6r09snZ_13gluon_storage5batch13validate_body"),
        "gluon_storage::batch::validate_body"
    );
    // The crate hash differs between builds of the same function; the name
    // does not.
    assert_eq!(
        demangle(V0_DB_GET),
        demangle("_RNvMs6_NtCs6Pzd6r09snZ_13gluon_storage2dbNtB5_2Db3get")
    );
}

#[test]
fn demangles_v0_generics() {
    assert_eq!(
        demangle(V0_GENERIC_LOCK),
        "gluon_storage::db::lock::<gluon_storage::db::Current>"
    );
    assert_eq!(
        demangle(V0_RAWVEC_RESERVE),
        "<alloc::raw_vec::RawVecInner<_>>::reserve::do_reserve_and_handle::<alloc::alloc::Global>"
    );
    assert_eq!(demangle(V0_DROP_GLUE_MUTEX_GUARD), DROP_GLUE_MUTEX_GUARD);
}

#[test]
fn demangles_v0_back_references() {
    // `B<n>_` names an earlier path; the old demangler skipped it, which
    // lost the type or merged it with its neighbour (`drop_glue::Op`).
    assert_eq!(
        demangle(V0_TRAIT_IMPL),
        "<gluon_storage::batch::BatchIter as core::iter::traits::iterator::Iterator>::next"
    );
    assert_eq!(
        demangle(V0_TRAIT_IMPL_FS),
        "<gluon_storage::fs::std_fs::StdWritable as gluon_storage::fs::WritableFile>::append"
    );
    assert_eq!(
        demangle(V0_TIMESPEC_NOW),
        "<std::sys::pal::unix::time::Timespec>::now"
    );
    assert_eq!(demangle(V0_CLOSURE), "p2::run_new::{closure#1}");
}

#[test]
fn demangles_v0_std_lock_slow_paths() {
    assert_eq!(demangle(V0_MUTEX_LOCK_CONTENDED), MUTEX_LOCK_CONTENDED);
    assert_eq!(demangle(V0_RWLOCK_READ_CONTENDED), RWLOCK_READ_CONTENDED);
    assert_eq!(demangle(V0_RWLOCK_WRITE_CONTENDED), RWLOCK_WRITE_CONTENDED);
}

#[test]
fn demangles_legacy_paths_and_drops_the_hash() {
    assert_eq!(
        demangle(LEGACY_MUTEX_LOCK_CONTENDED),
        "std::sys::sync::mutex::futex::Mutex::lock_contended"
    );
    assert_eq!(
        demangle(LEGACY_RWLOCK_READ_CONTENDED),
        "std::sys::sync::rwlock::queue::RwLock::read_contended"
    );
    assert_eq!(
        demangle(LEGACY_RWLOCK_WRITE_CONTENDED),
        "std::sys::sync::rwlock::queue::RwLock::write_contended"
    );
    assert_eq!(
        demangle(LEGACY_RAWVEC_RESERVE),
        "alloc::raw_vec::RawVec<T,A>::reserve::do_reserve_and_handle"
    );
    assert_eq!(
        demangle(LEGACY_DROP_IN_PLACE_MUTEX_GUARD),
        "core::ptr::drop_in_place<std::sync::poison::mutex::MutexGuard<alloc::vec::Vec<u8>>>"
    );
    // Two builds of one function differ only by hash; the demangled names agree.
    assert_eq!(
        demangle("_ZN3std3sys4sync5mutex5futex5Mutex14lock_contended17h0123456789abcdefE"),
        demangle(LEGACY_MUTEX_LOCK_CONTENDED)
    );
}

#[test]
fn non_rust_names_are_unchanged() {
    for name in [
        "pread",
        "__psynch_mutexwait",
        "_pthread_start",
        "thread_start",
        "start",
        "main",
        "???",
        "",
        "-[NSRunLoop(NSRunLoop) runMode:beforeDate:]",
        "Thread",
        // A bare prefix, and a legacy prefix with no path, are not symbols.
        "_R",
        "_ZN3std",
    ] {
        assert_eq!(demangle(name), name, "{name:?}");
    }
}

#[test]
fn garbage_and_truncated_symbols_never_panic() {
    for bad in [
        "_R99999999999999999999x",
        "_RNv5ab",
        "_R7",
        "_Rs",
        "_R0_",
        "_RB99999999999_",
        "_RNvB0_3foo",
        "_RINvNtB2_3fooEB2_",
        "_ZN99999999999999999999E",
        "_ZN3std17h0123456789abcdefE",
        "_ZN$LT$$GT$17h0123456789abcdefE",
        "_R\u{0}\u{ff}",
        "_ZN\u{00e9}\u{4e2d}E",
        "\u{4e2d}\u{6587}",
    ] {
        let _ = demangle(bad);
    }
    // Every prefix of real symbols, and every real symbol with one byte
    // replaced, is handled.
    for sym in [
        V0_DB_GET,
        V0_GENERIC_LOCK,
        V0_TRAIT_IMPL,
        V0_RAWVEC_RESERVE,
        V0_DROP_GLUE_MUTEX_GUARD,
        LEGACY_MUTEX_LOCK_CONTENDED,
        LEGACY_DROP_IN_PLACE_MUTEX_GUARD,
    ] {
        for n in 0..=sym.len() {
            let _ = demangle(&sym[..n]);
        }
        let b = sym.as_bytes();
        for i in 0..b.len() {
            for &r in b"0_9BZ$." {
                let mut m = b.to_vec();
                m[i] = r;
                let _ = demangle(&String::from_utf8(m).unwrap());
            }
        }
    }
    // A very long input.
    let long = format!("_R{}", "Nt".repeat(50_000));
    let _ = demangle(&long);
    let long = format!("_ZN{}E", "3foo".repeat(50_000));
    let _ = demangle(&long);
}

#[test]
fn demangled_frames_with_spaces_survive_folding_and_ranking() {
    // A trait-impl name holds spaces (`<T as Trait>::f`); the folded form
    // reads the count after the last space, so the name must round-trip.
    let name = demangle(V0_TRAIT_IMPL);
    let folded = format!("Thread;work;{name} 3\nThread;work;{DB_GET} 2\n");
    let stacks = parse_folded(&folded).expect("parse");
    assert_eq!(stacks[0].frames, ["Thread", "work", name.as_str()]);
    let top = top_self_frames(&folded, 2).expect("top");
    assert_eq!(top[0].frame, name);
    assert_eq!(top[0].self_samples, 3);
    assert_eq!(top[1].frame, DB_GET);
}

#[test]
fn folds_the_sample_call_graph() {
    let folded = fold_sample_output(SAMPLE).expect("fold");
    // The thread parked in pthread_join is dropped; self time is count
    // minus children.
    assert_eq!(
        folded,
        "Thread;thread_start;<gluon_storage::db::Db>::get 2\n\
         Thread;thread_start;<gluon_storage::db::Db>::get;<gluon_storage::db::Db>::pin;__psynch_mutexwait 5\n\
         Thread;thread_start;<gluon_storage::db::Db>::get;pread 1\n"
    );
    let stacks = parse_folded(&folded).expect("parse back");
    assert_eq!(stacks.len(), 3);
    let top = top_self_frames(&folded, 1).expect("top");
    assert_eq!(top[0].frame, "__psynch_mutexwait");
    let lw = lock_wait(&folded, 1_000_000, 4).expect("lock wait");
    assert_eq!(lw.mutex_samples, 5);
    assert_eq!(lw.mutex_ns_per_op, 1_250_000.0);
}

#[test]
fn fold_rejects_text_without_a_call_graph() {
    assert!(fold_sample_output("").is_err());
    assert!(fold_sample_output("no graph here\n").is_err());
    // A child that outweighs its parent is an error, not a panic.
    let bad = "Call graph:\n    1 Thread_1\n    + 5 child  (in x) + 1  [0x1]\n";
    assert!(fold_sample_output(bad).is_err());
}

fn bin(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_gluon-bench"))
        .args(args)
        .output()
        .expect("spawn gluon-bench")
}

#[test]
fn cli_load_run_report_end_to_end() {
    let dir: PathBuf = env::temp_dir().join(format!("gluon-bench-cli-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let d = dir.to_str().unwrap();
    let out = dir.join("out.jsonl");
    let o = out.to_str().unwrap();
    fs::create_dir_all(&dir).unwrap();

    let common = [
        "--dir",
        d,
        "--keys",
        "500",
        "--value-size",
        "50",
        "--out",
        o,
    ];
    let r = bin(&[&["load"][..], &common[..]].concat());
    assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    // A second load into the same directory is refused.
    assert!(!bin(&[&["load"][..], &common[..]].concat()).status.success());

    for w in ["ycsb-a", "ycsb-e", "scanall", "readmissing"] {
        let r = bin(&["run", w, "--dir", d, "--ops", "300", "--out", o]);
        assert!(
            r.status.success(),
            "{w}: {}",
            String::from_utf8_lossy(&r.stderr)
        );
    }
    for readers in ["1", "2"] {
        let r = bin(&[
            "run",
            "ycsb-c",
            "--dir",
            d,
            "--ops",
            "300",
            "--readers",
            readers,
            "--writers",
            "1",
            "--out",
            o,
        ]);
        assert!(r.status.success(), "{}", String::from_utf8_lossy(&r.stderr));
    }

    let text = fs::read_to_string(&out).unwrap();
    let records: Vec<RunRecord> = text
        .lines()
        .filter_map(|l| RunRecord::from_json_line(l).ok())
        .collect();
    assert_eq!(records.len(), 7, "{text}");
    assert_eq!(records[0].workload, "load-sequential");
    assert_eq!(records[0].key_count, 500);
    assert_eq!(records[1].workload, "ycsb-a");
    assert_eq!(records[1].key_count, 500, "run reads the dataset meta");
    assert_eq!(records[1].ops, 300);

    let rep = bin(&["report", o]);
    let rep = String::from_utf8_lossy(&rep.stdout).to_string();
    assert!(
        rep.contains("ycsb-a") && rep.contains("reader scaling: ycsb-c"),
        "{rep}"
    );
    assert!(rep.contains("100.0%"), "one reader is 100%: {rep}");

    let bad = bin(&["run", "ycsb-a", "--dir", d, "--bogus", "1"]);
    assert!(!bad.status.success());
    assert_ne!(bad.status.code(), Some(101));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn fold_drops_the_paced_writers_sleep() {
    let text = "Call graph:\n    10 Thread_1\n    + 10 work  (in x) + 1  [0x1]\n    +   6 nanosleep  (in libsystem_c.dylib) + 1  [0x2]\n    +     6 __semwait_signal  (in libsystem_kernel.dylib) + 8  [0x3]\n    +   4 pread  (in libsystem_kernel.dylib) + 8  [0x4]\n";
    let folded = fold_sample_output(text).expect("fold");
    assert_eq!(folded, "Thread;work;pread 4\n");
}

// Slice 057 (§4.2): lock-wait accounting with the names the real demangler
// produces. `Mutex::lock_contended` as a v0 symbol now reads
// `<std::sys::sync::mutex::futex::Mutex>::lock_contended`, which does not
// contain the old marker substring, so every wait would silently vanish from
// the profile summaries unless the markers follow.

/// One folded line: root `Thread`, `work`, the given frames, then a leaf the
/// kernel parks in (`__ulock_wait` is what macOS shows under std's futex
/// locks and queue rwlock).
fn parked_in(frames: &[&str], samples: u64) -> String {
    format!("Thread;work;{};__ulock_wait {samples}\n", frames.join(";"))
}

#[test]
fn lock_wait_counts_demangled_v0_std_mutex_and_rwlock_waits() {
    let folded = [
        parked_in(&[DB_GET, MUTEX_LOCK_CONTENDED], 7),
        parked_in(&[DB_GET, RWLOCK_READ_CONTENDED], 3),
        parked_in(&[DB_GET, RWLOCK_WRITE_CONTENDED], 2),
        // Not a wait: plain work.
        "Thread;work;<gluon_storage::db::Db>::get;pread 4\n".to_string(),
    ]
    .concat();
    let lw = lock_wait(&folded, 1_000_000, 4).expect("lock wait");
    assert_eq!(lw.total_samples, 16);
    assert_eq!(lw.mutex_samples, 7, "{lw:?}");
    assert_eq!(lw.rwlock_samples, 5, "{lw:?}");
    assert_eq!(lw.mutex_ns_per_op, 1_750_000.0);
    assert_eq!(lw.rwlock_ns_per_op, 1_250_000.0);
}

#[test]
fn lock_wait_counts_demangled_legacy_std_mutex_and_rwlock_waits() {
    let folded = [
        parked_in(
            &[
                DB_GET,
                "std::sys::sync::mutex::futex::Mutex::lock_contended",
            ],
            6,
        ),
        parked_in(
            &[
                DB_GET,
                "std::sys::sync::rwlock::queue::RwLock::read_contended",
            ],
            4,
        ),
        parked_in(
            &[
                DB_GET,
                "std::sys::sync::rwlock::queue::RwLock::write_contended",
            ],
            1,
        ),
    ]
    .concat();
    let lw = lock_wait(&folded, 1_000_000, 1).expect("lock wait");
    assert_eq!(lw.mutex_samples, 6, "{lw:?}");
    assert_eq!(lw.rwlock_samples, 5, "{lw:?}");
}

#[test]
fn lock_wait_pipeline_from_mangled_symbols_matches_the_pinned_names() {
    // Raw symbol -> `demangle` -> folded text -> `lock_wait`, for v0 and
    // legacy spellings of the same three slow paths.
    let mut folded = String::new();
    for (sym, samples) in [
        (V0_MUTEX_LOCK_CONTENDED, 5),
        (LEGACY_MUTEX_LOCK_CONTENDED, 2),
        (V0_RWLOCK_READ_CONTENDED, 4),
        (LEGACY_RWLOCK_READ_CONTENDED, 3),
        (V0_RWLOCK_WRITE_CONTENDED, 1),
        (LEGACY_RWLOCK_WRITE_CONTENDED, 6),
    ] {
        folded.push_str(&parked_in(&[DB_GET, &demangle(sym)], samples));
    }
    let lw = lock_wait(&folded, 1_000, 1).expect("lock wait");
    assert_eq!(lw.mutex_samples, 7, "{lw:?}");
    assert_eq!(lw.rwlock_samples, 14, "{lw:?}");
}

/// macOS `sample` text whose frames are mangled: a `get` blocked 7 samples
/// in a mutex slow path, 3 in a rwlock slow path, 2 reading.
const SAMPLE_LOCKS: &str = "\
Call graph:
    12 Thread_1   DispatchQueue_1: com.apple.main-thread  (serial)
    + 12 thread_start  (in libsystem_pthread.dylib) + 8  [0x1]
    +   12 _RNvMs6_NtCs65o5b8hfjSp_13gluon_storage2dbNtB5_2Db3get  (in gluon-bench) + 52  [0x2]  db.rs:1077
    +     7 _RNvMNtNtNtNtCslElat0oqjV8_3std3sys4sync5mutex5futexNtB2_5Mutex14lock_contended  (in gluon-bench) + 80  [0x3]
    +     ! 7 __ulock_wait  (in libsystem_kernel.dylib) + 8  [0x4]
    +     3 _RNvMNtNtNtNtCslElat0oqjV8_3std3sys4sync6rwlock5queueNtB2_6RwLock14read_contended  (in gluon-bench) + 40  [0x5]
    +     ! 3 __ulock_wait  (in libsystem_kernel.dylib) + 8  [0x6]
    +     2 pread  (in libsystem_kernel.dylib) + 8,4  [0x7]

Total number in stack (recursive counted multiple, when >=5):
        12 thread_start
";

#[test]
fn sample_with_mangled_std_lock_frames_folds_and_counts_waits() {
    let folded = fold_sample_output(SAMPLE_LOCKS).expect("fold");
    assert_eq!(
        folded,
        format!(
            "Thread;thread_start;{DB_GET};{MUTEX_LOCK_CONTENDED};__ulock_wait 7\n\
             Thread;thread_start;{DB_GET};{RWLOCK_READ_CONTENDED};__ulock_wait 3\n\
             Thread;thread_start;{DB_GET};pread 2\n"
        )
    );
    let lw = lock_wait(&folded, 1_000_000, 4).expect("lock wait");
    assert_eq!(lw.mutex_samples, 7, "{lw:?}");
    assert_eq!(lw.rwlock_samples, 3, "{lw:?}");
    assert_eq!(lw.mutex_ns_per_op, 1_750_000.0);
    assert_eq!(lw.rwlock_ns_per_op, 750_000.0);
}

#[test]
fn a_frame_that_only_mentions_a_lock_type_is_not_a_wait() {
    // Real drop glue for a `MutexGuard`, as a leaf (self time) and as a
    // frame above real work, is not a wait. Neither is a frame generic over
    // a `Mutex`, a `RwLock` or a lock module's path, even above a
    // semaphore park: `RwLock` inside generic arguments is not a rwlock
    // context (slice 057 review, Low 1: `classify` matches frames with
    // their generics removed).
    let generic_over_mutex =
        "<gluon_storage::cache::Shard<std::sync::poison::mutex::Mutex<u8>>>::get";
    let generic_over_rwlock = "<alloc::sync::Arc<std::sync::poison::rwlock::RwLock<u8>>>::clone";
    let drop_in_place =
        "core::ptr::drop_in_place<std::sync::poison::mutex::MutexGuard<alloc::vec::Vec<u8>>>";
    let folded = format!(
        "Thread;work;{DB_GET};{DROP_GLUE_MUTEX_GUARD} 5\n\
         Thread;work;{DB_GET};{DROP_GLUE_MUTEX_GUARD};pread 3\n\
         Thread;work;{DB_GET};{generic_over_mutex} 2\n\
         Thread;work;{DB_GET};{generic_over_rwlock} 2\n\
         Thread;work;{DB_GET};{drop_in_place} 1\n\
         Thread;{generic_over_rwlock};_dispatch_semaphore_wait 5\n"
    );
    let lw = lock_wait(&folded, 1_000_000, 1).expect("lock wait");
    assert_eq!(lw.total_samples, 18);
    assert_eq!(lw.mutex_samples, 0, "{lw:?}");
    assert_eq!(lw.rwlock_samples, 0, "{lw:?}");
    assert_eq!(lw.mutex_ns_per_op, 0.0);
    assert_eq!(lw.rwlock_ns_per_op, 0.0);
}

#[test]
fn a_real_wait_is_still_counted_beside_a_lock_type_mention() {
    // The same stack holds drop glue mentioning `MutexGuard` above a real
    // contended `lock`: the wait is found, once.
    let folded = parked_in(&[DB_GET, DROP_GLUE_MUTEX_GUARD, MUTEX_LOCK_CONTENDED], 9);
    let lw = lock_wait(&folded, 1_000_000, 3).expect("lock wait");
    assert_eq!(lw.mutex_samples, 9, "{lw:?}");
    assert_eq!(lw.rwlock_samples, 0, "{lw:?}");
}

#[test]
fn semaphore_park_under_the_memtable_is_still_a_rwlock_wait() {
    // `RWLOCK_CONTEXT` names the memtable, whose rwlock slow path is
    // inlined; its demangled name `<gluon_storage::memtable::Memtable>::insert`
    // must still select it.
    let insert = demangle("_RNvMs9_NtCs6Pzd6r09snZ_13gluon_storage8memtableNtB5_8Memtable6insert");
    let folded = format!(
        "Thread;work;{insert};_dispatch_semaphore_wait 4\n\
         Thread;work;{DB_GET};_dispatch_semaphore_wait 6\n"
    );
    let lw = lock_wait(&folded, 1_000_000, 1).expect("lock wait");
    assert_eq!(lw.rwlock_samples, 4, "{lw:?}");
    assert_eq!(lw.mutex_samples, 0, "{lw:?}");
}
