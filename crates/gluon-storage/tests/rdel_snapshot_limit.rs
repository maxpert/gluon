//! Slice RD-1: range deletes held by a snapshot, at `Options::default()`:
//! where one compaction refuses them, and what gets the store out again.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_snapshot_limit`.

mod rdel_e2e_util;
mod rdel_gc_util;
mod rdel_util;

use std::time::Duration;

use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Error, Options};

use rdel_e2e_util::open_ok;
use rdel_gc_util::{self as gc, dkey, shuffled, watch};

/// More disjoint deletes than the store takes before it refuses a write.
const N: u64 = 700_000;
const SEED: u64 = 1_001;
/// Every `SPOT`th `i` has a key under its delete and one beside it.
const SPOT: u64 = 100;
const GIB: u64 = 1 << 30;

fn is_over<T: std::fmt::Debug>(r: &gluon_storage::Result<T>) -> bool {
    matches!(r, Err(Error::OverBudget(_)))
}

fn fragments(db: &Db) -> u64 {
    let s = db.range_del_stats();
    s.tables.iter().map(|t| u64::from(t.rd_fragments)).sum()
}

/// Every acknowledged delete with a key under it reads as deleted, and the
/// keys beside the deletes live.
fn reads(db: &Db, acked: &[bool], ctx: &str) {
    for i in (0..N).step_by(SPOT as usize) {
        if acked[i as usize] {
            assert_eq!(db.get(&dkey(i, b'a')).unwrap(), None, "{ctx}: d{i:08}a");
        }
        assert_eq!(
            db.get(&dkey(i, b'c')).unwrap().as_deref(),
            Some(&b"live"[..]),
            "{ctx}: d{i:08}c"
        );
    }
}

/// The store out of its refusal: no fragment left, and at the defaults it
/// takes writes, range deletes and a full compaction again.
fn healthy_at_defaults(fs: &SimFs, acked: &[bool], ctx: &str) {
    let db = open_ok(fs, &Options::default(), ctx);
    gc::no_fragments(&db, ctx);
    reads(&db, acked, ctx);
    db.put(b"after", b"v").unwrap();
    db.delete_range(b"after", Some(b"aftes")).unwrap();
    db.compact_all().unwrap();
    assert_eq!(db.get(b"after").unwrap(), None, "{ctx}");
    assert_eq!(db.memory_usage().carry_refusals, 0, "{ctx}");
    gc::no_fragments(&db, ctx);
}

#[test]
fn past_the_limit_and_out() {
    let ctx = "past the limit at the defaults";
    watch(ctx, Duration::from_secs(300), move |step| {
        let fs = SimFs::new();
        let db = open_ok(&fs, &Options::default(), ctx);
        for i in (0..N).step_by(SPOT as usize) {
            db.put(&dkey(i, b'a'), b"dead").unwrap();
            db.put(&dkey(i, b'c'), b"live").unwrap();
        }
        let snap = db.snapshot();
        step.at("range deletes until one is refused");
        let mut acked = vec![false; N as usize];
        let mut first_carry = None;
        let mut refused = None;
        for (j, &i) in shuffled(N, SEED).iter().enumerate() {
            match db.delete_range(&dkey(i, b'a'), Some(&dkey(i, b'b'))) {
                Ok(_) => acked[i as usize] = true,
                Err(e) => {
                    refused = Some((j, e));
                    break;
                }
            }
            if j % 500 == 0 && first_carry.is_none() && db.memory_usage().carry_refusals > 0 {
                first_carry = Some((j, db.shape().tables, fragments(&db)));
            }
        }
        let (j, e) = refused.expect("fixture: no write was refused");
        eprintln!("first carry refusal {first_carry:?}; write {j} refused: {e}");
        eprintln!(
            "{:?}; {} fragments; {:?}",
            db.shape(),
            fragments(&db),
            db.memory_usage()
        );
        assert!(matches!(e, Error::OverBudget(_)), "{e}");
        assert!(is_over(&db.put(b"x", b"v")), "a put is refused too");
        assert!(db.background_error().is_none(), "nothing is poisoned");
        reads(&db, &acked, ctx);

        step.at("the snapshot drops");
        drop(snap);
        let (c, a) = (db.compact(), db.compact_all());
        eprintln!("snapshot dropped: compact {c:?}\n  compact_all {a:?}");
        assert!(is_over(&c) && is_over(&a));
        drop(db);

        step.at("a larger budget alone");
        let f = fs.fork();
        let mut o = Options::default();
        o.memory_budget = GIB;
        let db = open_ok(&f, &o, ctx);
        let a = db.compact_all();
        eprintln!("1 GiB: compact_all {a:?}; {:?}", db.memory_usage());
        drop(db);

        step.at("a larger budget and table_bytes");
        let f = fs.fork();
        o.table_bytes = GIB;
        let db = open_ok(&f, &o, ctx);
        let a = db.compact_all();
        eprintln!(
            "1 GiB + table_bytes: compact_all {a:?}; {:?}",
            db.memory_usage()
        );
        a.unwrap();
        gc::no_fragments(&db, ctx);
        drop(db);
        healthy_at_defaults(&f, &acked, "after the larger budget and table_bytes");

        step.at("the default budget, one L1 table at a time");
        let f = fs.fork();
        let mut o = Options::default();
        o.background = Background::Manual;
        o.l0_compaction_trigger = 64;
        o.level_base_bytes = 1;
        o.level_multiplier = u64::MAX;
        let db = open_ok(&f, &o, ctx);
        let mut steps = 0;
        while db.run_background_once().unwrap() {
            steps += 1;
        }
        eprintln!("{steps} steps: {:?}; {}", db.shape(), fragments(&db));
        let a = db.compact_all();
        eprintln!("default budget: compact_all {a:?}; {:?}", db.shape());
        a.unwrap();
        gc::no_fragments(&db, ctx);
        drop(db);
        healthy_at_defaults(&f, &acked, "after the L1 steps");
    });
}
