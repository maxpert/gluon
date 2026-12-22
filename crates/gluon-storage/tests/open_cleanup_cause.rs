//! Slice RPR-1, item 5: whoever sees `Poisoned` finds the cause in
//! `Db::background_error`.
//!
//! A manifest append that fails poisons the manifest under the state lock.
//! The other background step can meet that poisoned manifest, and poison the
//! store, before the first has kept its cause. The window is held open
//! without a hook in the engine: the step that failed drops the only handle
//! of the table it wrote after it has let go of the state lock and before it
//! returns, which closes the table's file, and [`CloseFs`] holds that close
//! at a gate. So the cause must be kept by the time the lock is released.
//!
//! The two calls that roll the manifest cannot be held this way: their
//! step's table is installed by then.

mod bg_util;

use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use bg_util::{Ev, Gate, HookFs, OpenOnDrop, is_manifest, is_table};
use gluon_storage::db::Background;
use gluon_storage::fs::{FileLock, Fs, ReadableFile, SimFs, WritableFile};
use gluon_storage::{Db, Error, Options};

/// A hang guard: no passing run waits for it.
const HANG: Duration = Duration::from_secs(20);

/// The table whose close waits at the gate, once it is armed.
#[derive(Debug)]
struct Close {
    path: Mutex<Option<PathBuf>>,
    gate: Arc<Gate>,
}

#[derive(Debug)]
struct CloseFs {
    inner: Arc<HookFs>,
    close: Arc<Close>,
}

#[derive(Debug)]
struct CloseFile {
    inner: Arc<dyn ReadableFile>,
    path: PathBuf,
    close: Arc<Close>,
}

impl ReadableFile for CloseFile {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.inner.read_exact_at(offset, buf)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Drop for CloseFile {
    fn drop(&mut self) {
        let held = self.close.path.lock().unwrap().as_ref() == Some(&self.path);
        if held {
            self.close.gate.pass();
        }
    }
}

impl Fs for CloseFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(Arc::new(CloseFile {
            inner: self.inner.open(path)?,
            path: path.to_path_buf(),
            close: Arc::clone(&self.close),
        }))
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
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fails {
    Flush,
    Compaction,
}

/// A compaction and a flush each have their table written; the append of
/// `first` fails, the other step meets the poisoned manifest and poisons the
/// store, and only then does `first` go on.
fn the_cause_is_there(first: Fails) {
    let hook = HookFs::over(&SimFs::new());
    let close = Arc::new(Close {
        path: Mutex::new(None),
        gate: Gate::new(),
    });
    let fs = Arc::new(CloseFs {
        inner: Arc::clone(&hook),
        close: Arc::clone(&close),
    });
    let mut o = Options::legacy_runs();
    o.background = Background::Threads;
    o.l0_compaction_trigger = 2;
    o.block_cache_bytes = 0;
    o.reserve_bytes = Some(0);
    let db = Db::open(fs, Path::new("/db"), o).expect("open");
    db.put(b"a", b"1").expect("put");
    db.flush().expect("flush");

    // From here the tables written are: this flush's (0), the output of the
    // compaction it triggers (1), and the next flush's (2).
    let (compaction, flush) = (Gate::new(), Gate::new());
    let _open = [&compaction, &flush, &close.gate].map(|g| OpenOnDrop(Arc::clone(g)));
    let (created, failed) = (AtomicUsize::new(0), AtomicBool::new(false));
    let (c, f, closing) = (
        Arc::clone(&compaction),
        Arc::clone(&flush),
        Arc::clone(&close),
    );
    let paths = Mutex::new([const { None::<PathBuf> }; 2]);
    hook.set_hook(move |ev| {
        match ev {
            Ev::Create(p) if is_table(p) => {
                let i = created.fetch_add(1, Ordering::SeqCst);
                if i > 0 {
                    // It is created as `build-{n}.gtb`, and read as `{n}.gtb`.
                    let name = p.file_name().and_then(|n| n.to_str()).expect("a name");
                    let name = name.strip_prefix("build-").unwrap_or(name);
                    paths.lock().unwrap()[i - 1] = Some(p.with_file_name(name));
                    [&c, &f][i - 1].pass();
                }
            }
            Ev::Append { path, .. }
                if is_manifest(path)
                    && created.load(Ordering::SeqCst) == 3
                    && !failed.swap(true, Ordering::SeqCst) =>
            {
                let i = usize::from(first == Fails::Flush);
                *closing.path.lock().unwrap() = paths.lock().unwrap()[i].clone();
                return Err(io::Error::other("planted by the test"));
            }
            _ => {}
        }
        Ok(())
    });
    db.put(b"a", b"2").expect("put");
    db.flush().expect("flush");
    assert!(compaction.wait_waiters(1, HANG), "the compaction's output");
    db.put(b"b", b"1").expect("put");

    thread::scope(|s| {
        // Inside the scope too: a failed assertion must not leave it waiting.
        let _open = [&compaction, &flush, &close.gate].map(|g| OpenOnDrop(Arc::clone(g)));
        let flushed = s.spawn(|| db.flush());
        assert!(flush.wait_waiters(1, HANG), "the flush's table");
        let (one, other) = match first {
            Fails::Flush => (&flush, &compaction),
            Fails::Compaction => (&compaction, &flush),
        };
        one.open();
        assert!(
            close.gate.wait_waiters(1, HANG),
            "{first:?} failed, and closes its table"
        );
        other.open();
        // Returns when the store is poisoned: a compaction is running, or
        // due, until then.
        let seen = match first {
            Fails::Flush => db.compact(),
            Fails::Compaction => flushed.join().expect("the flushing thread"),
        };
        assert!(matches!(seen, Err(Error::Poisoned)), "{seen:?}");
        let cause = db.background_error();
        assert!(
            cause
                .as_ref()
                .is_some_and(|e| e.to_string().contains("planted")),
            "{first:?} failed first: `Poisoned` seen, and the cause is {cause:?}"
        );
    });
}

#[test]
fn a_flush_that_fails_keeps_its_cause_before_a_compaction_poisons() {
    the_cause_is_there(Fails::Flush);
}

#[test]
fn a_compaction_that_fails_keeps_its_cause_before_a_flush_poisons() {
    the_cause_is_there(Fails::Compaction);
}
