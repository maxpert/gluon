//! Slice 014 (WAL parity), acceptance 1 on real files: `StdFs` hands every
//! acknowledged write to the OS, so a real process crash keeps it.
//!
//! - `flush` puts every appended byte in the kernel: another descriptor
//!   (`std::fs::read`) sees it.
//! - A child process (this test binary, rerun on one test) opens a store,
//!   makes unsynced writes, and exits with `std::process::exit`, which runs
//!   no destructor, so nothing still buffered in the process reaches the
//!   kernel. The parent reopens the store: every write the child
//!   acknowledged must be there. Two such crash and recover cycles, for
//!   `StdFs` and `StdFs::uncached()`.
//!
//! A real process crash cannot lose what the kernel holds, so these tests
//! say nothing about power loss; `wal_parity_crash.rs` covers that.
//!
//! Files live under `CARGO_TARGET_TMPDIR`.

use std::collections::BTreeMap;
use std::env;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use gluon_storage::fs::{Fs, StdFs};
use gluon_storage::{Db, Options, WriteBatch};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

/// Set in the child: the store directory.
const CHILD_DIR: &str = "GLUON_PARITY_CHILD_DIR";
/// Set in the child: the test it runs, and the cycle.
const CHILD_TEST: &str = "GLUON_PARITY_CHILD_TEST";
const CHILD_CYCLE: &str = "GLUON_PARITY_CHILD_CYCLE";
/// The child's exit code once its writes are acknowledged.
const CHILD_EXIT: i32 = 86;
const MARKER: &str = "GLUON_PARITY_CHILD_ACKED";
const CYCLES: u32 = 2;

/// A fresh directory for one test; removed again when the test passes.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
            .join(format!("gluon-wal_parity-{name}-{}", std::process::id()));
        if p.exists() {
            std::fs::remove_dir_all(&p).unwrap();
        }
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

fn fs_of(kind: &str) -> Arc<dyn Fs> {
    match kind {
        "std" => Arc::new(StdFs),
        "uncached" => StdFs::uncached(),
        _ => panic!("unknown fs kind {kind}"),
    }
}

// ---------------------------------------------------------------------------
// flush

/// After `flush`, another descriptor reads every appended byte, for small
/// appends and for one above `StdFs`'s 1 MiB buffer, in a WAL-like and a
/// table file, through both file systems.
#[test]
fn flush_hands_appended_bytes_to_the_os() {
    for kind in ["std", "uncached"] {
        for name in ["000000000000000a.log", "000000000000000b.gtb"] {
            let ctx = format!("{kind} {name}");
            let dir = TempDir::new(&format!("flush-{kind}-{name}"));
            let fs = fs_of(kind);
            let p = dir.0.join(name);
            let mut f = fs.create(&p).unwrap();
            let mut want = Vec::new();
            for piece in [&b"first "[..], b"second ", &[7u8; 3000]] {
                f.append(piece).unwrap();
                want.extend_from_slice(piece);
            }
            f.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
            let got = std::fs::read(&p).unwrap();
            assert!(
                got == want,
                "{ctx}: after flush another descriptor reads {} of {} bytes",
                got.len(),
                want.len()
            );

            let big: Vec<u8> = (0..(2u32 << 20) + 5).map(|i| (i % 253) as u8).collect();
            f.append(&big).unwrap();
            f.append(b"tail").unwrap();
            want.extend_from_slice(&big);
            want.extend_from_slice(b"tail");
            f.flush()
                .unwrap_or_else(|e| panic!("{ctx}: second flush: {e}"));
            let got = std::fs::read(&p).unwrap();
            assert!(
                got == want,
                "{ctx}: after the second flush another descriptor reads {} of {} bytes",
                got.len(),
                want.len()
            );
            assert_eq!(f.len(), want.len() as u64, "{ctx}: len");
            f.sync().unwrap();
        }
    }
}

/// Dropping a writer hands what it still holds to the OS (the
/// `WritableFile` contract, matching `SimFs`).
#[test]
fn dropping_a_writer_hands_its_bytes_to_the_os() {
    for kind in ["std", "uncached"] {
        for name in ["000000000000000c.log", "000000000000000d.gtb"] {
            let ctx = format!("{kind} {name}");
            let dir = TempDir::new(&format!("drop-{kind}-{name}"));
            let fs = fs_of(kind);
            let p = dir.0.join(name);
            let mut f = fs.create(&p).unwrap();
            f.append(b"dropped ").unwrap();
            f.append(&[3u8; 5000]).unwrap();
            drop(f);
            let got = std::fs::read(&p).unwrap();
            assert_eq!(got.len(), 5008, "{ctx}: bytes after the drop");
            assert!(got.starts_with(b"dropped "), "{ctx}");
        }
    }
}

// ---------------------------------------------------------------------------
// A real process crash

fn opts() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 64 << 20;
        o.wal_segment_bytes = 64 << 20;
        o.sync_writes = false;
        o
    }
}

/// The writes of `cycle`, applied to `m`, with no sync anywhere: about
/// 200 KiB of WAL, far below `StdFs`'s 1 MiB buffer.
fn workload(db: Option<&Db>, cycle: u32, m: &mut Model) -> u64 {
    let mut acked = 0;
    for i in 0..1500u32 {
        let k = format!("c{cycle}-k{i:05}").into_bytes();
        let v = format!("value {cycle}/{i} {}", "x".repeat((i % 100) as usize)).into_bytes();
        if let Some(db) = db {
            db.put(&k, &v).unwrap();
        }
        m.insert(k, v);
        acked += 1;
        if i % 10 == 9 {
            let d = format!("c{cycle}-k{:05}", i - 5).into_bytes();
            if let Some(db) = db {
                db.delete(&d).unwrap();
            }
            m.remove(&d);
            acked += 1;
        }
    }
    let mut b = WriteBatch::new();
    for j in 0..40u32 {
        let k = format!("c{cycle}-batch{j:02}").into_bytes();
        b.put(&k, b"in a batch");
        m.insert(k, b"in a batch".to_vec());
    }
    b.delete(format!("c{cycle}-k00000").as_bytes());
    m.remove(format!("c{cycle}-k00000").as_bytes());
    if let Some(db) = db {
        db.write(&b, false).unwrap();
    }
    acked + 1
}

/// In the child: open the store, run the cycle's writes, report, and exit
/// without running any destructor.
fn child(kind: &str, dir: &Path, cycle: u32) -> ! {
    let db = Db::open(fs_of(kind), dir, opts()).unwrap();
    let mut scratch = Model::new();
    let acked = workload(Some(&db), cycle, &mut scratch);
    let mut out = std::io::stdout();
    writeln!(out, "{MARKER} {acked}").unwrap();
    out.flush().unwrap();
    std::process::exit(CHILD_EXIT);
}

/// Runs this test binary on `test` alone, as the child for `cycle`.
fn spawn_child(test: &str, dir: &Path, cycle: u32) {
    let exe = env::current_exe().unwrap();
    let out = Command::new(exe)
        .args([test, "--exact", "--nocapture", "--test-threads", "1"])
        .env(CHILD_DIR, dir)
        .env(CHILD_TEST, test)
        .env(CHILD_CYCLE, cycle.to_string())
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.code() == Some(CHILD_EXIT) && stdout.contains(MARKER),
        "{test}: cycle {cycle}: the child did not finish its writes: {}\n\
         stdout:\n{stdout}\nstderr:\n{stderr}",
        out.status
    );
}

fn process_crash_cycles(test: &str, kind: &str) {
    if let Ok(dir) = env::var(CHILD_DIR) {
        if env::var(CHILD_TEST).as_deref() == Ok(test) {
            let cycle: u32 = env::var(CHILD_CYCLE).unwrap().parse().unwrap();
            child(kind, Path::new(&dir), cycle);
        }
        return;
    }
    let dir = TempDir::new(test);
    let mut m = Model::new();
    for cycle in 0..CYCLES {
        spawn_child(test, &dir.0, cycle);
        let acked = workload(None, cycle, &mut m);
        let db = Db::open(fs_of(kind), &dir.0, opts())
            .unwrap_or_else(|e| panic!("{test}: cycle {cycle}: reopen: {e}"));
        let got = db.scan(b"", None, usize::MAX).unwrap();
        let want: Vec<(Vec<u8>, Vec<u8>)> = m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        if got != want {
            let missing = want.iter().filter(|p| !got.contains(p)).count();
            panic!(
                "{test}: cycle {cycle}: after the child's process crash the store holds {} \
                 pairs, want {} ({missing} acknowledged pairs missing; the child acknowledged \
                 {acked} unsynced writes)",
                got.len(),
                want.len()
            );
        }
        for (k, v) in want.iter().step_by(97) {
            assert_eq!(
                db.get(k).unwrap().as_ref(),
                Some(v),
                "{test}: cycle {cycle}: get"
            );
        }
        // A clean close: what the reopen recovered is already sealed.
        drop(db);
    }
}

#[test]
fn unsynced_writes_survive_a_process_crash_std() {
    process_crash_cycles("unsynced_writes_survive_a_process_crash_std", "std");
}

#[test]
fn unsynced_writes_survive_a_process_crash_uncached() {
    process_crash_cycles(
        "unsynced_writes_survive_a_process_crash_uncached",
        "uncached",
    );
}
