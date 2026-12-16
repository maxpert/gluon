//! Slice 050, acceptance 6: **concurrency.**
//!
//! - **Load:** 8 readers (gets of present and absent keys, and forward
//!   scans), 1 writer and background compaction (`Threads`), at 2× and
//!   below the shells. Every result equals the model, with no error. The
//!   readers read the fixture's keys (`k…`), which the writer never
//!   touches; the writer's keys (`w…`) are checked at the end.
//! - **Forced transitions** (deterministic hooks, no sleeps): a demotion
//!   while a reader holds the Full form, and a promotion while a reader
//!   holds the shell. The reader is parked inside a key page read of the
//!   table (`LogFs::hold`, cache off), the hook runs, the reader is
//!   released and must answer right; the table then has its new form.
//!
//! Not testable yet: reverse scans (`Db` has no reverse iterator before
//! slice 048b).
//!
//! Seeds: `GLUON_META_SEEDS` (default 2) pick the readers' keys.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test meta_concurrent`.

mod meta_util;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gluon_storage::Db;
use gluon_storage::db::Background;
use gluon_storage::table_cache::TableForm;

use meta_util::named::{key_in, shells, unpinned_full};
use meta_util::*;

const READERS: u64 = 8;

fn load(seed: u64, share: Share) {
    let s = big();
    let ctx = format!("seed {seed}, {share:?}");
    let (db, fs) = s.open_with(share, Cache::Cold, |o| {
        o.background = Background::Threads;
        o.memtable_bytes = 128 << 10;
    });
    fs.set_logging(false);
    let db = Arc::new(db);
    let stop = Arc::new(AtomicBool::new(false));
    let ops = if RELEASE { 4_000 } else { 800 };
    let readers: Vec<_> = (0..READERS)
        .map(|r| {
            let db = Arc::clone(&db);
            let ctx = format!("{ctx}, reader {r}");
            let p = Planted::here();
            std::thread::spawn(move || {
                p.plant();
                let s = big();
                let mut rng = Rng::new(seed * 100 + r);
                for _ in 0..ops {
                    let i = rng.below(s.n);
                    match rng.below(20) {
                        0 => {
                            let start = s.key(i);
                            let got = db.scan(&start, Some(b"l"), 64).unwrap_or_else(|e| {
                                panic!("{ctx}: scan from {}: {e}", show(&start))
                            });
                            let want: Vec<(Vec<u8>, Vec<u8>)> = (i..s.n.min(i + 64))
                                .map(|j| (s.key(j), s.value(j)))
                                .collect();
                            assert!(
                                got == want,
                                "{ctx}: scan from {}: {} pairs",
                                show(&start),
                                got.len()
                            );
                        }
                        1..=4 => get_none(&db, &absent_key(i), &ctx),
                        _ => get_ok(s, &db, i, &ctx),
                    }
                }
            })
        })
        .collect();
    let writer = {
        let db = Arc::clone(&db);
        let stop = Arc::clone(&stop);
        std::thread::spawn(move || {
            let mut n = 0u64;
            while !stop.load(Ordering::Relaxed) || n < 2_000 {
                let k = format!("w{n:015}").into_bytes();
                db.put(&k, &value(&k, seed, 100)).unwrap();
                n += 1;
                if n >= 200_000 {
                    break;
                }
            }
            n
        })
    };
    for r in readers {
        r.join().unwrap();
    }
    let st = db.table_cache_stats();
    assert!(
        st.shell_loads > 0,
        "{ctx}: no table was read as a shell: {st:?}"
    );
    stop.store(true, Ordering::Relaxed);
    let written = writer.join().unwrap();
    for n in (0..written).step_by(97) {
        let k = format!("w{n:015}").into_bytes();
        let got = db.get(&k).unwrap();
        assert_eq!(got, Some(value(&k, seed, 100)), "{ctx}: writer key {n}");
    }
    let db = Arc::try_unwrap(db).ok().unwrap();
    db.close().unwrap();
}

#[test]
fn readers_writer_and_compaction_at_two_x() {
    for_each_seed("readers_writer_and_compaction_at_two_x", 2, |seed| {
        load(seed, Share::TwoX)
    });
}

#[test]
fn readers_writer_and_compaction_below_the_shells() {
    for_each_seed(
        "readers_writer_and_compaction_below_the_shells",
        2,
        |seed| load(seed, Share::BelowShells),
    );
}

/// Parks a reader of table `number` inside one of its key page reads, runs
/// `transition`, releases the reader and checks its answer.
fn while_a_reader_holds(
    s: &'static Store,
    db: &Arc<Db>,
    fs: &LogFs,
    number: u64,
    transition: impl FnOnce(),
) {
    let t = s
        .tables
        .iter()
        .find(|t| t.number == number)
        .unwrap()
        .clone();
    fs.hold(move |r| {
        r.table == number && !t.touches_meta(r) && r.offset < u64::from(t.group_pages) * PS
    });
    let _release = fs.releaser();
    let reader = {
        let db = Arc::clone(db);
        let p = Planted::here();
        std::thread::spawn(move || {
            p.plant();
            get_ok(s, &db, key_in(s, number), "the parked reader");
        })
    };
    fs.wait_held();
    transition();
    fs.release();
    reader.join().unwrap();
}

#[test]
fn a_demotion_and_a_promotion_while_readers_hold_each_form() {
    let s = big();
    let (db, fs) = s.open(Share::TwoX, Cache::Off);
    db.check_table_cache().unwrap();
    let db = Arc::new(db);
    let full = unpinned_full(&db);
    assert!(
        full.len() >= 4,
        "fixture: {} unpinned Full tables",
        full.len()
    );

    // A demotion while a reader holds the Full form.
    let a = full[0];
    while_a_reader_holds(s, &db, &fs, a, || {
        assert!(
            db.demote_table(a).unwrap(),
            "demote {a} while a reader holds it"
        );
    });
    assert_eq!(
        charges(&db)[&a].form,
        TableForm::Shell,
        "{a} after its demotion"
    );
    get_ok(s, &db, key_in(s, a), "after the demotion");

    // Room for a promotion: two more demotions.
    for &n in &full[1..3] {
        assert!(db.demote_table(n).unwrap(), "demote {n}");
    }
    let b = *shells(&db).iter().find(|&&n| n != a).unwrap();
    while_a_reader_holds(s, &db, &fs, b, || {
        assert!(
            db.promote_table(b).unwrap(),
            "promote {b} while a reader holds its shell"
        );
    });
    assert_eq!(
        charges(&db)[&b].form,
        TableForm::Full,
        "{b} after its promotion"
    );
    get_ok(s, &db, key_in(s, b), "after the promotion");
    let u = db.memory_usage();
    assert!(u.metadata.live <= u.metadata.limit && !u.over, "{u:?}");
    named_charges_settle(s, &db, Cache::Off);
}

/// Once the parked readers are gone, the charges add up again.
fn named_charges_settle(s: &Store, db: &Db, cache: Cache) {
    meta_util::named::assert_charges_exact(s, db, cache, "after the forced transitions");
}
