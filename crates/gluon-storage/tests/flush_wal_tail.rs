//! Regression for the Linux-only `flush_drop_crash` failure.
//!
//! In `Background::Threads`, `Db::flush` returns once the flush's manifest
//! edit is synced and installed; the flush worker deletes the WAL segments
//! below the edit's log number afterwards, still inside the flush step
//! (`Core::flush_body`, step 3). So a log of file-system operations started
//! after `flush()` returned can begin with the previous flush's deletions,
//! before the next flush's table and edit. That is legal: each deletion
//! follows the sync of the edit that made its segment unneeded. On Linux the
//! worker was often descheduled until the caller blocked in the next
//! `flush()`, and `flush_drop_crash` took such a deletion for the next
//! flush's, with `log[edit..removed]` panicking on `removed < edit`.
//!
//! This test forces that interleaving with a gate: the worker is held at the
//! first flush's WAL deletion until the second flush's seal has created its WAL
//! segment. It then checks the order of deletions over the whole log (every
//! deletion of segment `s` follows a manifest sync that follows the creation of
//! a segment above `s`, which is the edit recording that log number), and that
//! the window `flush_drop_crash` uses (from the flush's own table creation)
//! holds only the second flush's deletions, while the window from the hook's
//! installation does not.

mod bg_util;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bg_util::{Ev, Gate, HookFs, OpenOnDrop, is_log, is_manifest, is_table, within};
use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Options};

const SHORT: Duration = Duration::from_secs(30);

type Log = Arc<Mutex<Vec<(&'static str, PathBuf)>>>;

fn name(ev: &Ev<'_>) -> &'static str {
    match ev {
        Ev::Create(_) => "create",
        Ev::Append { .. } => "append",
        Ev::Sync(_) => "sync",
        Ev::Open(_) => "open",
        Ev::Read { .. } => "read",
        Ev::Rename(..) => "rename",
        Ev::Remove(_) => "remove",
        Ev::SyncDir(_) => "sync_dir",
        Ev::SyncFile(_) => "sync_file",
    }
}

fn segment(p: &Path) -> u64 {
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap();
    u64::from_str_radix(stem, 16).unwrap()
}

fn position_from(
    log: &[(&'static str, PathBuf)],
    from: usize,
    f: impl Fn(&(&'static str, PathBuf)) -> bool,
) -> Option<usize> {
    log[from..].iter().position(f).map(|i| i + from)
}

#[test]
fn threads_wal_deletion_after_flush_returns_is_ordered_and_outside_the_next_window() {
    let sim = SimFs::new();
    let fs = HookFs::over(&sim);
    let opts = {
        // `Options` is `#[non_exhaustive]`.
        let mut o = Options::plain();
        o.background = Background::Threads;
        o.memtable_bytes = 8 << 20;
        // Only seals create WAL segments.
        o.wal_segment_bytes = 64 << 20;
        o.l0_compaction_trigger = 10_000;
        o.l0_stop_trigger = 10_000;
        // A merge of that many tables has a large reserve.
        o.memory_budget = 4 << 30;
        o.level_base_bytes = 1 << 40;
        o.sync_writes = false;
        o.block_cache_bytes = 0;
        o
    };
    let db = Db::open(fs.clone(), Path::new("/db"), opts).unwrap();

    let log: Log = Arc::default();
    let gate = Gate::new();
    let hold = Arc::new(AtomicBool::new(true));
    {
        let (log, gate, hold) = (Arc::clone(&log), Arc::clone(&gate), Arc::clone(&hold));
        fs.set_hook(move |ev| {
            // Hold the first flush's WAL deletion on the worker; it is
            // logged when it runs.
            if matches!(ev, Ev::Remove(p) if is_log(p)) && hold.load(Ordering::SeqCst) {
                gate.pass();
            }
            log.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((name(ev), ev.path().to_path_buf()));
            // The second flush's seal created its segment: let the first
            // flush's deletion run now, inside the second flush's log.
            if matches!(ev, Ev::Create(p) if is_log(p)) && !hold.load(Ordering::SeqCst) {
                gate.open();
            }
            Ok(())
        });
    }
    let _release = OpenOnDrop(Arc::clone(&gate));

    for i in 0..20u32 {
        db.put(format!("a{i:03}").as_bytes(), b"one").unwrap();
    }
    db.flush().unwrap();
    assert!(
        gate.wait_waiters(1, SHORT),
        "the first flush's WAL deletion never reached the gate"
    );

    // As `flush_drop_crash::faulty_flush`: writes, then the window starts
    // and the next flush runs.
    for i in 0..20u32 {
        db.put(format!("a{i:03}").as_bytes(), b"two").unwrap();
    }
    let window = log.lock().unwrap().len();
    hold.store(false, Ordering::SeqCst);
    let db = within("second flush", SHORT, move || {
        db.flush().unwrap();
        db
    });
    // Joins the worker after it finished the second flush's step, deletions
    // included.
    within("close", SHORT, move || db.close().unwrap());
    fs.clear_hook();
    let log = log.lock().unwrap().clone();

    // Rule 3 over the whole log.
    for (i, (k, p)) in log.iter().enumerate() {
        if *k != "remove" || !is_log(p) {
            continue;
        }
        let s = segment(p);
        let ok = log[..i]
            .iter()
            .enumerate()
            .filter(|(_, (k, q))| *k == "create" && is_log(q) && segment(q) > s)
            .any(|(c, _)| {
                log[c..i]
                    .iter()
                    .any(|(k, q)| *k == "sync" && is_manifest(q))
            });
        assert!(
            ok,
            "segment {s:x} removed at {i} before an edit above it was synced: {log:?}"
        );
    }

    // The second flush's window, as `flush_drop_crash` read it.
    let seal = position_from(&log, window, |(k, p)| *k == "create" && is_log(p))
        .unwrap_or_else(|| panic!("no seal in the window: {log:?}"));
    let created = position_from(&log, window, |(k, p)| *k == "create" && is_table(p))
        .unwrap_or_else(|| panic!("no table in the window: {log:?}"));
    let edit = position_from(&log, created, |(k, p)| *k == "append" && is_manifest(p))
        .unwrap_or_else(|| panic!("no edit in the window: {log:?}"));
    let first_remove = position_from(&log, window, |(k, p)| *k == "remove" && is_log(p))
        .unwrap_or_else(|| panic!("no WAL deletion in the window: {log:?}"));
    // The interleaving the gate forces: the first flush's deletion lands in
    // the second flush's window, after its seal and before its table.
    assert!(
        seal < first_remove && first_remove < created,
        "seal {seal}, first deletion {first_remove}, table {created}: {log:?}"
    );
    assert!(
        segment(&log[first_remove].1) < segment(&log[seal].1),
        "{log:?}"
    );
    // So the window from the hook's installation would see a deletion
    // before the edit, which is the false positive; from the flush's table
    // on, the first deletion follows the edit's sync.
    assert!(first_remove < edit);
    let removed = position_from(&log, created, |(k, p)| *k == "remove" && is_log(p))
        .unwrap_or_else(|| panic!("the second flush deleted no WAL segment: {log:?}"));
    assert!(
        log[edit..removed]
            .iter()
            .any(|(k, p)| *k == "sync" && is_manifest(p)),
        "the second flush deleted a WAL segment before its edit was synced: {log:?}"
    );
}
