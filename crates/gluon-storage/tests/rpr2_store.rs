//! Slice RPR-2 (`the design notes`), what is not repair:
//!
//! - **Item 4:** `compact_all` alone rewrites the tables whose codec differs
//!   from the options', and stops there: a call with nothing to change
//!   writes no table, also when values were stored raw because compression
//!   did not help them.
//! - **Item 5:** a failed `Db::checkpoint` holds the copy's lock until its
//!   clean-up is done; a dangling symlink is `InvalidArgument`.
//! - **Item 6** (the FMT-W review's missing test about an open): a dead
//!   segment numbered below one that could not be read stays too.

mod audit_util;
mod bg_util;
mod cc_util;
mod cd_util;
mod ce_util;
mod verify_util;

use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use audit_util::{WAL_HEADER_LEN, wal_reseal};
use bg_util::{Ev, HookFs};
use ce_util::{MIN, describe, is_packed, key, lname, noise, open, put_all, tables, text};
use gluon_storage::compress::Codec;
use gluon_storage::db::ValueLayout;
use gluon_storage::fs::{Fs, SimFs, SimOp, SimRng, StdFs};
use gluon_storage::{Db, Error, Options};
use verify_util::{TableInfo, arc, dir, live_segments, state};

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

// ───────────────────────────── item 4 ─────────────────────────────

fn codecs(layout: ValueLayout, codec: Codec, bottommost: Option<Codec>) -> Options {
    let mut o = ce_util::opts(layout, codec);
    o.compression.bottommost_codec = bottommost;
    o
}

/// The table files: a table that is rewritten gets a new number.
fn files(fs: &SimFs) -> Vec<String> {
    let mut names = fs.list(dir()).expect("list");
    names.retain(|n| n.ends_with(".gtb"));
    names
}

/// A closed store under `o` that holds `pairs`, compacted.
fn compacted(o: &Options, pairs: &Pairs, what: &str) -> SimFs {
    let fs = SimFs::new();
    let db = open(&fs, o, what);
    put_all(&db, pairs, what);
    db.compact_all().expect("compact_all");
    db.close().expect("close");
    fs
}

/// Reopened with another codec and with no key written, the first
/// `compact_all` converts every table, and neither the second one nor one
/// after a reopen writes any. The codec of what it writes is the bottommost
/// one (design 06 §I.6).
#[test]
fn compact_all_alone_converts_to_the_codec_once() {
    use Codec::{None as Raw, Simdlz};
    let mut r = SimRng::new(0x7270_7204);
    let pairs: Pairs = (0..200)
        .map(|i| (key(i), text(&mut r, 600 + 5 * i as usize)))
        .collect();
    let mut bad = Vec::new();
    for layout in ce_util::layouts() {
        for (from, to, packed) in [
            ((Raw, None), (Simdlz, None), true),
            ((Simdlz, None), (Raw, None), false),
            ((Raw, None), (Raw, Some(Simdlz)), true),
            ((Simdlz, None), (Simdlz, Some(Raw)), false),
        ] {
            let what = format!("{}: {from:?} to {to:?}", lname(layout));
            let fs = compacted(&codecs(layout, from.0, from.1), &pairs, &what);
            let was = tables(&fs);
            assert!(
                !was.is_empty() && was.iter().all(|t| is_packed(t) != packed),
                "{what}: fixture: {}",
                describe(&was)
            );
            let to = codecs(layout, to.0, to.1);
            let db = open(&fs, &to, &what);
            db.compact_all().expect("compact_all");
            let first = files(&fs);
            db.compact_all().expect("compact_all");
            if files(&fs) != first {
                bad.push(format!("{what}: the second call wrote tables"));
            }
            assert!(cd_util::scan_all(&db).unwrap() == pairs, "{what}: the scan");
            db.close().expect("close");
            let ts = tables(&fs);
            let ilv = layout != ValueLayout::Runs;
            let done =
                |t: &TableInfo| is_packed(t) == packed && (t.footer.ilv_map_pages > 0) == ilv;
            if !ts.iter().all(done) {
                bad.push(format!("{what}: not converted: {}", describe(&ts)));
            }

            let last = files(&fs);
            let db = open(&fs, &to, &what);
            db.compact_all().expect("compact_all");
            db.close().expect("close");
            if files(&fs) != last {
                bad.push(format!("{what}: a call after a reopen wrote tables"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Values that pack, then values that do not, then values too small to try,
/// cut into tables that hold only one kind (and a few that hold two).
fn three_kinds(o: &mut Options) -> Pairs {
    o.table_bytes = 64 << 10;
    let mut r = SimRng::new(0x7270_7205);
    let mut pairs = Pairs::new();
    pairs.extend((0..200).map(|i| (key(i), text(&mut r, 1_000))));
    pairs.extend((200..400).map(|i| (key(i), noise(&mut r, 1_000))));
    pairs.extend((400..1_800).map(|i| (key(i), text(&mut r, 100))));
    pairs
}

/// The store has tables of each of [`three_kinds`], those of values that
/// pack packed.
#[track_caller]
fn assert_kinds(fs: &SimFs, what: &str) {
    let (mut packed, mut incompressible, mut small) = (0, 0, 0);
    let ts = tables(fs);
    for t in &ts {
        let entries = ce_util::entries(&arc(fs), t, what);
        if is_packed(t) {
            packed += 1;
        } else if entries.iter().all(|e| e.bytes.len() > MIN) {
            incompressible += 1;
        } else if entries.iter().all(|e| e.bytes.len() <= MIN) {
            small += 1;
        }
    }
    assert!(
        packed > 0 && incompressible > 0 && small > 0,
        "{what}: {packed} packed, {incompressible} incompressible, {small} small: {}",
        describe(&ts)
    );
}

/// A table that stays raw under the new codec looks as it did under the old
/// one: the call that turns compression on still ends, one level down at
/// most, and the next one writes nothing.
#[test]
fn a_table_that_stays_raw_is_not_rewritten_by_every_call() {
    for layout in ce_util::layouts() {
        let what = lname(layout);
        let (mut off, mut on) = (ce_util::off(layout), ce_util::on(layout));
        three_kinds(&mut off);
        let pairs = three_kinds(&mut on);
        let fs = compacted(&off, &pairs, &what);
        let db = open(&fs, &on, &what);
        let deepest = |db: &Db| db.shape().tables.iter().rposition(|&n| n > 0);
        let was = deepest(&db).expect("tables");
        db.compact_all().expect("compact_all");
        let first = files(&fs);
        let shape = db.shape();
        assert!(deepest(&db) <= Some(was + 1), "{what}: L{was} to {shape:?}");
        db.compact_all().expect("compact_all");
        assert!(files(&fs) == first, "{what}: the second call wrote tables");
        assert!(cd_util::scan_all(&db).unwrap() == pairs, "{what}: the scan");
        db.close().expect("close");
        assert_kinds(&fs, &what);
    }
}

/// A store of raw tables is opened and compacted again and again with no
/// write: it goes down one level at most, and from then on nothing is
/// written. Being that deep does not keep a change of the codec or of the
/// layout from being applied, except that raw tables need a write first to
/// be compressed.
#[test]
fn idle_opens_do_not_sink_a_store_of_raw_tables() {
    let layouts = ce_util::layouts();
    for (layout, another) in [(layouts[0], layouts[1]), (layouts[1], layouts[0])] {
        for base in [256 << 20, 64 << 10] {
            let what = format!("{}, a level base of {base} B", lname(layout));
            let with = |mut o: Options| {
                let pairs = three_kinds(&mut o);
                o.level_base_bytes = base;
                o.level_multiplier = 4;
                (o, pairs)
            };
            let (off, mut pairs) = with(ce_util::off(layout));
            let (on, _) = with(ce_util::on(layout));
            let fs = compacted(&off, &pairs, &what);
            let deepest = |db: &Db| db.shape().tables.iter().rposition(|&n| n > 0);
            let call = |o: &Options| {
                let db = open(&fs, o, &what);
                let was = deepest(&db).expect("tables");
                db.compact_all().expect("compact_all");
                let now = deepest(&db).expect("tables");
                db.close().expect("close");
                (was, now)
            };
            let (natural, first) = call(&on);
            assert_eq!(first, natural + 1, "{what}: the call that converts");
            assert_kinds(&fs, &what);
            let written = files(&fs);
            for i in 2..8 {
                assert_eq!(call(&on), (first, first), "{what}: open {i}");
                assert!(files(&fs) == written, "{what}: open {i} wrote tables");
            }

            // Not the ambiguous case: packed tables with the codec off, and
            // another layout.
            call(&off);
            let raw = tables(&fs);
            assert!(!raw.iter().any(is_packed), "{what}: {}", describe(&raw));
            let written = files(&fs);
            call(&on);
            assert!(files(&fs) == written, "{what}: deeper than its size needs");
            call(&with(ce_util::off(another)).0);
            let ilv = another != ValueLayout::Runs;
            let ts = tables(&fs);
            let done = ts.iter().all(|t| (t.footer.ilv_map_pages > 0) == ilv);
            assert!(done, "{what}: the layout: {}", describe(&ts));

            // The way out: write a key first.
            let (on, _) = with(ce_util::on(another));
            let db = open(&fs, &on, &what);
            let last = (key(9_999), b"value".to_vec());
            put_all(&db, std::slice::from_ref(&last), &what);
            db.compact_all().expect("compact_all");
            pairs.push(last);
            assert!(cd_util::scan_all(&db).unwrap() == pairs, "{what}: the scan");
            db.close().expect("close");
            assert_kinds(&fs, &what);
        }
    }
}

// ───────────────────────────── item 5 ─────────────────────────────

/// The last step of a checkpoint fails, when the copy is already a store
/// that opens. Until the clean-up has removed it all, nobody else can lock
/// the copy: each of the clean-up's operations tries to.
#[test]
fn a_failed_checkpoint_is_locked_until_it_is_cleaned_up() {
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let db = Db::open(hook.clone(), dir(), verify_util::opts()).expect("open");
    db.put(b"key", b"value").expect("put");
    let copy = Path::new("/copy");
    let lock = copy.join("LOCK");

    let failed = AtomicBool::new(false);
    // The clean-up's operations, and whether the lock was held in each.
    let seen: Arc<Mutex<Vec<(String, bool)>>> = Arc::default();
    {
        let (sim, seen, lock) = (sim.clone(), Arc::clone(&seen), lock.clone());
        hook.set_hook(move |e| {
            if failed.load(Ordering::SeqCst) {
                let held = sim
                    .lock(&lock)
                    .is_err_and(|e| e.kind() == ErrorKind::WouldBlock);
                seen.lock().unwrap().push((format!("{e:?}"), held));
            } else if let Ev::SyncDir(d) = e
                && *d == Path::new("/")
            {
                assert!(sim.exists(&copy.join("CURRENT")), "fixture: the last step");
                failed.store(true, Ordering::SeqCst);
                return Err(io::Error::other("the last sync"));
            }
            Ok(())
        });
    }
    let r = db.checkpoint(copy);
    hook.clear_hook();
    assert!(matches!(r, Err(Error::Io(_))), "{r:?}");
    let seen = seen.lock().unwrap();
    let removes = seen.iter().filter(|(e, _)| e.starts_with("Remove")).count();
    assert!(removes >= 5, "fixture: the clean-up: {seen:?}");
    let free: Vec<&String> = seen.iter().filter(|(_, h)| !h).map(|(e, _)| e).collect();
    assert!(free.is_empty(), "not locked at {free:?}");
    drop(sim.lock(&lock).expect("the lock after the call"));
}

/// The link is not the caller's directory to replace, and what it names is
/// not created. On a real disk: `SimFs` has no symlinks.
#[test]
fn a_dangling_symlink_is_no_place_for_a_checkpoint() {
    let root = ce_util::Scratch::new("rpr2-symlink");
    std::fs::create_dir_all(&root.0).expect("create_dir_all");
    let (copy, nowhere) = (root.0.join("copy"), root.0.join("nowhere"));
    std::os::unix::fs::symlink(&nowhere, &copy).expect("symlink");
    let db = Db::open(Arc::new(StdFs), &root.0.join("db"), verify_util::opts()).expect("open");
    db.put(b"key", b"value").expect("put");
    let r = db.checkpoint(&copy);
    assert!(matches!(r, Err(Error::InvalidArgument(_))), "{r:?}");
    assert_eq!(std::fs::read_link(&copy).expect("the link"), nowhere);
    assert!(!nowhere.exists(), "the link's target was created");
}

// ───────────────────────────── item 6 ─────────────────────────────

/// Segments leave `wal/` from the highest number down, and stop at one that
/// could not be read: what is below it may be needed with it. The read that
/// fails is the segment's `k`-th and every later one, as an open that cannot
/// read a header at all fails before it deletes anything.
#[test]
fn an_open_keeps_the_dead_segments_below_an_unread_one() {
    let base = SimFs::new();
    for i in 0..4u8 {
        let db = verify_util::open(&base, verify_util::opts()).expect("open");
        db.put(&[i], b"value").expect("put");
        db.flush().expect("flush");
        db.close().expect("close");
    }
    let floor = state(&arc(&base), dir()).log_number;
    let mut used = base.list(dir()).expect("list");
    used.extend(base.list(&dir().join("wal")).expect("list"));
    let mut free = (1..floor).filter(|n| !used.iter().any(|u| u.contains(&format!("{n:016x}"))));
    let live = live_segments(&arc(&base), dir()).swap_remove(0).1;
    let mut dead = |_| {
        let n = free.next().expect("fixture: a free number below the floor");
        let path = dir().join("wal").join(format!("{n:016x}.log"));
        let mut b = live[..WAL_HEADER_LEN].to_vec();
        b[0x10..0x18].copy_from_slice(&n.to_le_bytes());
        b[0x18..0x28].fill(0);
        wal_reseal(&path, &mut b);
        let mut f = base.create(&path).expect("create");
        f.append(&b).expect("append");
        f.sync().expect("sync");
        path
    };
    let [below, unread]: [PathBuf; 2] = [0, 1].map(&mut dead);
    base.sync_dir(&dir().join("wal")).expect("sync_dir");

    let mut opened = 0;
    for k in 0..4 {
        let fs = base.fork();
        let (p, reads) = (unread.clone(), AtomicU64::new(0));
        let pred = move |x: &Path| x == p && reads.fetch_add(1, Ordering::SeqCst) >= k;
        fs.fail_next(SimOp::Read, pred, ErrorKind::Other, u64::MAX);
        let r = verify_util::open(&fs, verify_util::opts()).map(drop);
        fs.clear_faults();
        if fs.faults_fired() == 0 {
            continue;
        }
        opened += u32::from(r.is_ok());
        for p in [&unread, &below] {
            assert!(fs.exists(p), "read {k} fails: {} gone: {r:?}", p.display());
        }
        drop(verify_util::open(&fs, verify_util::opts()).expect("the next open"));
        assert!(!fs.exists(&unread) && !fs.exists(&below), "read {k}: then");
    }
    assert!(opened > 0, "fixture: no open got past the failed read");
}
