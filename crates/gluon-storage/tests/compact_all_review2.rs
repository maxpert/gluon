//! Slice 023 review, finding L2: requirement 5, the merge of a whole-level
//! step streams. With N upper tables, the step must not keep a table
//! iterator (and its block buffer) open per input table: at any moment at
//! most a constant number of input tables are being read, whatever N is.
//!
//! Measured through the file system: every read of an input table during
//! `compact_all` is logged in order (the block cache is off, so every block
//! read reaches the file system). An input table is "open" from its first
//! read to its last. A streaming merge of two sorted, disjoint levels reads
//! each level's tables one after the other, so at most one table per level
//! is open at once. A merge with one iterator per upper table positions
//! every one of them before it emits the first entry, and each stays open
//! until it is exhausted, so N tables are open at once.
//!
//! The store: L1 holds many small tables, L2 holds data, L0 and the
//! memtable are empty, so `compact_all` runs exactly one step, L1 → L2, in
//! `Inline` mode.

mod bg_util;
mod compact_all_util;
mod flush_drop_util;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use bg_util::{Ev, HookFs, is_table};
use compact_all_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, Options};

/// Tables of one level a streaming merge may have open at once, with
/// slack: the bound must not depend on the number of input tables.
const MAX_OPEN_PER_LEVEL: usize = 2;

fn options(base: u64, mult: u64) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 1 << 20;
        o.block_bytes = 256;
        o.table_bytes = 1024;
        o.l0_compaction_trigger = 1000;
        o.l0_stop_trigger = 1000;
        o.level_base_bytes = base;
        o.level_multiplier = mult;
        o.block_cache_bytes = 0;
        o.background = Background::Inline;
        o
    }
}

fn value(rng: &mut SimRng, tag: &str) -> Vec<u8> {
    let mut v = format!("{tag}-").into_bytes();
    let n = 30 + rng.below(30) as usize;
    v.extend((0..n).map(|_| b'a' + rng.below(26) as u8));
    v
}

#[test]
fn a_whole_level_step_reads_its_upper_tables_one_at_a_time() {
    let sim = SimFs::new();
    let hook = HookFs::over(&sim);
    let fs: Arc<dyn Fs> = hook.clone();
    let mut rng = SimRng::new(0x0023_0002);
    let u = keys(600);

    // Everything into L2: L1's target is 1 byte, L2's huge.
    let db = Db::open(Arc::clone(&fs), dir(), options(1, 1 << 40)).expect("open");
    for k in &u {
        db.put(k, &value(&mut rng, "a")).expect("put");
    }
    db.flush().expect("flush");
    db.compact().expect("compact");
    db.close().expect("close");

    // Then a second version of most keys into L1, whose target is huge.
    let db = Db::open(Arc::clone(&fs), dir(), options(1 << 30, 10)).expect("reopen");
    for (i, k) in u.iter().enumerate() {
        if i % 7 != 0 {
            db.put(k, &value(&mut rng, "b")).expect("put");
        }
    }
    db.flush().expect("flush");
    db.compact().expect("compact");
    let before = db.shape();
    assert_eq!(
        non_empty(&before),
        [1, 2],
        "fixture: want data in L1 and L2 only: {before:?}"
    );
    let n = before.tables[1];
    assert!(n >= 16, "fixture: want at least 16 L1 tables: {before:?}");

    let raw: Arc<dyn Fs> = Arc::new(sim.clone());
    let by_level = numbers_by_level(&raw);
    let l1: BTreeSet<u64> = by_level[1].iter().copied().collect();
    let inputs: BTreeSet<u64> = by_level.iter().flatten().copied().collect();

    // Every read of an input table, in order.
    let reads: Arc<Mutex<Vec<u64>>> = Arc::new(Mutex::new(Vec::new()));
    {
        let reads = Arc::clone(&reads);
        let inputs = inputs.clone();
        hook.set_hook(move |ev| {
            if let Ev::Read { path, .. } = ev
                && is_table(path)
            {
                let t = table_number(path);
                if inputs.contains(&t) {
                    reads.lock().unwrap_or_else(|e| e.into_inner()).push(t);
                }
            }
            Ok(())
        });
    }
    db.compact_all().expect("compact_all");
    hook.clear_hook();
    let after = db.shape();
    assert_eq!(non_empty(&after), [2], "compact_all: {after:?}");

    let reads = reads.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let mut span: BTreeMap<u64, (usize, usize)> = BTreeMap::new();
    for (i, t) in reads.iter().enumerate() {
        span.entry(*t).and_modify(|s| s.1 = i).or_insert((i, i));
    }
    assert_eq!(
        span.keys().copied().collect::<BTreeSet<u64>>(),
        inputs,
        "the step did not read every input table"
    );
    // The most tables of one level open at once.
    let peak = |level: &dyn Fn(u64) -> bool| -> usize {
        (0..reads.len())
            .map(|i| {
                span.iter()
                    .filter(|(t, (a, b))| level(**t) && *a <= i && i <= *b)
                    .count()
            })
            .max()
            .unwrap_or(0)
    };
    let upper = peak(&|t| l1.contains(&t));
    let lower = peak(&|t| !l1.contains(&t));
    assert!(
        upper <= MAX_OPEN_PER_LEVEL,
        "the L1 → L2 step had {upper} of its {n} upper tables open at once; a streaming merge \
         reads them one after the other (requirement 5)"
    );
    assert!(
        lower <= MAX_OPEN_PER_LEVEL,
        "the L1 → L2 step had {lower} of its lower tables open at once"
    );
    db.close().expect("close");
}
