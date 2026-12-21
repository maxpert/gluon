//! Regression for the Linux-only `store_safety_lock` failure ("open after
//! close: store busy").
//!
//! `StdFs::lock` is `flock`, whose lock belongs to the open file
//! description. A child process spawned by any thread of this process holds
//! a copy of every descriptor from `fork`/`clone` until its `exec` closes
//! the close-on-exec ones; with glibc's `posix_spawn` (`CLONE_VFORK`) only
//! the spawning thread waits for that. If the store lock's descriptor is
//! copied in that window and `close` merely closes it, the lock stays held
//! by the child's copy, and an open right after `close` returns is `Busy`.
//! `store_safety_lock` hit this because its child-process test spawns while
//! the other tests close and reopen stores.
//!
//! Stress: one thread spawns short-lived children in a loop while this one
//! closes and reopens a store. Every reopen must succeed. On macOS
//! `posix_spawn` is one system call, so this passes there regardless; it
//! failed on Linux before the guard unlocked explicitly on drop.

mod store_safety_util;

use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, StdFs};
use gluon_storage::{Db, Options};
use store_safety_util::TempDir;

const CYCLES: u32 = 400;
const SPAWNERS: usize = 2;

fn opts() -> Options {
    {
        // `Options` is `#[non_exhaustive]` (slice 028).
        let mut o = Options::legacy_runs();
        o.background = Background::Inline;
        o
    }
}

#[test]
fn reopen_after_close_succeeds_while_other_threads_spawn_children() {
    let t = TempDir::new("lock-spawn");
    let d = t.path().join("store");
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    let stop = Arc::new(AtomicBool::new(false));
    let spawned = Arc::new(AtomicU64::new(0));
    let spawners: Vec<_> = (0..SPAWNERS)
        .map(|_| {
            let (stop, spawned) = (Arc::clone(&stop), Arc::clone(&spawned));
            thread::spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    let st = Command::new("true")
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(Stdio::null())
                        .status()
                        .expect("spawn `true`");
                    assert!(st.success());
                    spawned.fetch_add(1, Ordering::Relaxed);
                }
            })
        })
        .collect();
    let mut failure = None;
    let mut db = Some(Db::open(Arc::clone(&fs), &d, opts()).unwrap());
    for i in 0..CYCLES {
        let k = format!("k{i}");
        let cur = db.take().unwrap();
        cur.put(k.as_bytes(), b"v").unwrap();
        // Alternate `close` and drop: both must release the lock before
        // they return.
        if i % 2 == 0 {
            cur.close().unwrap();
        } else {
            drop(cur);
        }
        match Db::open(Arc::clone(&fs), &d, opts()) {
            Ok(next) => db = Some(next),
            Err(e) => {
                failure = Some(format!("cycle {i}: open after close: {e}"));
                break;
            }
        }
    }
    stop.store(true, Ordering::Relaxed);
    for s in spawners {
        s.join().unwrap();
    }
    drop(db);
    assert!(
        spawned.load(Ordering::Relaxed) > 0,
        "no child was spawned meanwhile"
    );
    if let Some(f) = failure {
        panic!("{f} ({} children spawned)", spawned.load(Ordering::Relaxed));
    }
}
