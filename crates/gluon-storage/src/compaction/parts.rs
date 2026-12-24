//! One merge split by key range into parts that run at the same time.
//!
//! [`plan`] cuts the key range of a large pick into ranges of about equal
//! bytes. [`run`] merges each range on its own ([`super::merge`]) and joins
//! the outputs in key order. The engine then syncs the directory and commits
//! one manifest edit, as for a merge in one part.
//!
//! - **A user key never spans two parts.** A cut is a user key: every version
//!   of the keys below it goes to one part, the rest to the next.
//! - **The cuts come from the inputs alone**: the manifest's table bounds and
//!   sizes, and the root index pages. So the entries written never depend on
//!   timing. How many parts run does not change them either; it only moves
//!   the boundaries between tables, and leaves at most one small table more
//!   for each part.
//! - **One part** remains for a merge below `Options::compaction_split_bytes`
//!   (32 MiB) or of less than two tables, for a table rewritten in its own
//!   level (a full one is a bit larger than `table_bytes`, and would become two
//!   halves), and for a pick whose inputs have range tombstones: the carry is
//!   one list, charged and refused as a whole before the first output, and a
//!   tombstone may span every part.
//! - **Memory.** The parts together must fit the compaction's term of the
//!   background reserve plus a limited loan of what the metadata share has
//!   unused, which evicts no table that a reader loaded
//!   (`budget::parts_need`, `budget::parts_loan`); if they do not, there are
//!   fewer. Parts that run at the same time share one merge's read-ahead.
//! - **Threads.** With `Background::Threads` on real files, the step's own
//!   thread runs the first part and starts one thread for each other. They
//!   are joined before the step goes on, so none outlives it. In the other
//!   modes, and on a simulated file system, the parts run one after the other
//!   on the step's thread: what they do to the file system is replayable.
//! - **A part that fails** stops the others at their next user key. The job
//!   then ends as one merge would: a corrupt input removes every output of
//!   every part; any other error is returned, the engine poisons the store,
//!   and the next open deletes the `build-` files.

use std::panic::resume_unwind;
use std::thread;

use super::*;
use crate::db::Options;
use crate::fs::gate::{current_class, with_class};

#[cfg(test)]
thread_local! {
    /// The parts of the last split merge a step on this thread ran.
    pub(crate) static LAST_PARTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Into how many parts a job may be split, and what bounds their memory.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Split<'a> {
    pub opts: &'a Options,
    /// The most parts (`Options::compaction_threads`, resolved; 1 for a step
    /// the triggers start while writes are far from waiting for it).
    pub most: usize,
    /// Whether the parts run at the same time, each on a thread.
    pub threads: bool,
}

/// How a job is split.
pub(super) struct Plan {
    /// The first key of each part but the first, ascending.
    cuts: Vec<Vec<u8>>,
    /// The most distinct keys of one output.
    most_keys: u64,
    /// The pages each part reads ahead.
    read_pages: u64,
    /// The loan from the metadata share, held until the job ends.
    _loan: Option<CarryCharge>,
}

/// The parts of `pick`; `None`: one merge.
pub(super) fn plan(job: &Job<'_>, pick: &Pick) -> std::result::Result<Option<Plan>, Fail> {
    let inputs = || pick.inputs().map(|(_, t)| t);
    let bytes = inputs().fold(0u64, |n, t| n.saturating_add(t.meta.size));
    if job.split.most < 2
        || bytes < job.split.opts.compaction_split_bytes
        || pick.in_place()
        || inputs().any(|t| t.meta.rd.is_some())
    {
        return Ok(None);
    }
    // No part smaller than a table: more would only cut tables short.
    let whole_tables = bytes / job.table_bytes.max(1);
    let most = (job.split.most as u64).min(whole_tables);
    // One source per L0 table and one per deeper level.
    let heads = pick.levels().map(|(level, tables)| match level {
        0 => tables.len() as u64,
        _ => u64::from(!tables.is_empty()),
    });
    let heads = heads.sum();
    // The keys of a full output, from the densest input.
    let limit = budget::output_key_limit(job.table_bytes);
    let mut keys = if job.split.threads {
        dense_keys(job, inputs()).min(limit)
    } else {
        limit
    };
    if keys < limit && most > 1 && job.encode.is_some() && any_raw(pick)? {
        keys = limit;
    }
    let (parts, most_keys, loan) = fit(job, most, heads, keys);
    if parts < 2 {
        return Ok(None);
    }
    let cuts = cut_keys(pick, bytes, parts)?;
    Ok((!cuts.is_empty()).then_some(Plan {
        cuts,
        most_keys,
        read_pages: if job.split.threads {
            budget::part_read_pages(job.read_pages, parts)
        } else {
            job.read_pages
        },
        _loan: loan,
    }))
}

/// The keys of a full output that is as dense as the densest input, and an
/// eighth more.
fn dense_keys<'t>(job: &Job<'_>, inputs: impl Iterator<Item = &'t Arc<TableHandle>>) -> u64 {
    let keys = inputs
        .map(|t| {
            let of = |n: u64| u128::from(n);
            of(t.meta.entries) * of(job.table_bytes) / of(t.meta.size.max(1))
        })
        .max()
        .unwrap_or(0);
    let keys = u64::try_from(keys + keys / 8).unwrap_or(u64::MAX);
    keys.max(crate::filter::HASH_CHUNK as u64)
}

/// Whether some input has no packed value. Outputs that are encoded may then
/// hold many more keys than the inputs' sizes tell. Reads the footers (loaded:
/// the merge reads them anyway).
fn any_raw(pick: &Pick) -> std::result::Result<bool, Fail> {
    for (_, t) in pick.inputs() {
        let loaded = t.table();
        let loaded = loaded.map_err(|e| input_error(pick, e, Some(t.meta.number)))?;
        if loaded.table().footer().codec.codec_mask == 0 {
            return Ok(true);
        }
    }
    Ok(false)
}

/// The most parts, at most `most`, whose buffers fit, with the most distinct
/// keys an output of theirs may hold, at least `keys`, and the loan they need.
fn fit(job: &Job<'_>, most: u64, heads: u64, keys: u64) -> (u64, u64, Option<CarryCharge>) {
    let limit = budget::output_key_limit(job.table_bytes);
    if !job.split.threads {
        // One part at a time: what the reserve is for.
        return (most, limit, None);
    }
    let encode = job.encode.as_ref();
    let need = |parts: u64, keys: u64| {
        budget::parts_need(
            job.split.opts,
            encode.map(|e| (e.dictionaries, e.pool.as_ref().map_or(0, |p| p.threads()))),
            parts,
            heads,
            job.read_pages,
            keys,
        )
    };
    let ledger = job.tables.ledger();
    let loan_cap = budget::parts_loan(ledger.limits.metadata);
    let mut parts = most;
    while parts > 1 {
        let want = need(parts, keys).saturating_sub(job.builder_reserve);
        if want == 0 {
            // What is left goes to denser outputs than the inputs promise.
            let mut most_keys = keys;
            while most_keys < limit && need(parts, most_keys + keys) <= job.builder_reserve {
                most_keys += keys;
            }
            return (parts, most_keys.min(limit), None);
        }
        if want <= loan_cap {
            let mut loan = CarryCharge::new(ledger, None, 0, loan_cap);
            if loan.borrow(want) == want {
                return (parts, keys, Some(loan));
            }
        }
        parts -= 1;
    }
    (1, limit, None)
}

/// At most `parts - 1` keys, ascending, that cut the inputs' `bytes` into
/// ranges of about equal size. Each has inputs' keys on both sides.
///
/// Each point is a key and the bytes of one input up to it. Where the inputs
/// below L0 are many, their ends are points enough. Else every input's root
/// index page gives its own (loaded: the merge reads it anyway).
fn cut_keys(pick: &Pick, bytes: u64, parts: u64) -> std::result::Result<Vec<Vec<u8>>, Fail> {
    let deep = pick.inputs().filter(|(level, _)| *level > 0).count();
    let by_ends = deep as u64 >= 8 * parts;
    let mut points: Vec<(Vec<u8>, u64)> = Vec::new();
    for (_, t) in pick.inputs() {
        if by_ends {
            points.push((t.meta.largest.clone(), t.meta.size));
            continue;
        }
        let keys = t.table().and_then(|l| l.table().root_keys());
        let keys = keys.map_err(|e| input_error(pick, e, Some(t.meta.number)))?;
        let share = t.meta.size / keys.len().max(1) as u64;
        points.extend(keys.into_iter().map(|k| (k, share)));
    }
    points.sort_unstable();
    let last = points.last().map(|(k, _)| k.clone()).unwrap_or_default();
    let mut cuts: Vec<Vec<u8>> = Vec::new();
    let mut before = 0u64;
    for (key, share) in points {
        before = before.saturating_add(share);
        let next = cuts.len() as u64 + 1;
        // Just above `key`, so that `key` itself stays below the cut.
        let cut = succ(&key);
        if next < parts
            && u128::from(before) * u128::from(parts) >= u128::from(bytes) * u128::from(next)
            && key < last
            && cuts.last() != Some(&cut)
        {
            cuts.push(cut);
        }
    }
    Ok(cuts)
}

/// Sets the flag when it is dropped by a panic: the other parts end, and the
/// panic goes on once they did.
struct StopOnPanic<'a>(&'a AtomicBool);

impl Drop for StopOnPanic<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

/// What one part did, and the outputs it created.
type Done = (std::result::Result<Ran, Fail>, Vec<u64>);

/// [`super::run`] of a job split as `plan` says.
pub(super) fn run(job: &Job<'_>, pick: &Pick, next_file: &AtomicU64, plan: &Plan) -> Result<Ran> {
    #[cfg(test)]
    LAST_PARTS.with(|p| p.set(plan.cuts.len() + 1));
    let stop = AtomicBool::new(false);
    let encoders = pack::Shared::new(plan.cuts.len() + 1);
    let part = |i: usize| -> Done {
        let _guard = StopOnPanic(&stop);
        let keys = Part {
            from: i.checked_sub(1).map(|b| plan.cuts[b].as_slice()),
            to: plan.cuts.get(i).map(Vec::as_slice),
            most_keys: plan.most_keys,
            read_pages: plan.read_pages,
            stop: Some(&stop),
            encoders: Some(&encoders),
        };
        let mut w = Writer::new(job, pick, next_file, keys);
        let r = merge(job, pick, &mut w);
        if !matches!(r, Ok(Ran::Outputs(..))) {
            stop.store(true, Ordering::Relaxed);
        }
        // The open output, if any, closes with `w`.
        (r, std::mem::take(&mut w.created))
    };
    let done = if job.split.threads {
        at_once(plan.cuts.len() + 1, &part)
    } else {
        let mut done = Vec::with_capacity(plan.cuts.len() + 1);
        for i in 0..=plan.cuts.len() {
            done.push(part(i));
            if stop.load(Ordering::Relaxed) {
                break;
            }
        }
        done
    };
    join(job, done)
}

/// Runs parts `0..n` at the same time: the first on this thread, each other on
/// a thread of its own, joined before this returns. A part whose thread does
/// not start runs here, after the first.
fn at_once(n: usize, part: &(impl Fn(usize) -> Done + Sync)) -> Vec<Done> {
    let class = current_class();
    #[cfg(gluon_canary)]
    let canary = crate::page::canary::planted();
    thread::scope(|s| {
        let others: Vec<_> = (1..n)
            .map(|i| {
                thread::Builder::new()
                    .name("gluon-compact-part".to_owned())
                    .spawn_scoped(s, move || {
                        #[cfg(gluon_canary)]
                        crate::page::canary::plant(canary);
                        with_class(class, || part(i))
                    })
            })
            .collect();
        let mut done = vec![part(0)];
        for (i, h) in (1..n).zip(others) {
            done.push(match h {
                Ok(h) => h.join().unwrap_or_else(|p| resume_unwind(p)),
                Err(_) => part(i),
            });
        }
        done
    })
}

/// The job's result from its parts', in key order: the outputs of all; or the
/// error that ends the job, with every output removed if it is a corrupt
/// input.
fn join(job: &Job<'_>, done: Vec<Done>) -> Result<Ran> {
    let mut outputs = Vec::new();
    let mut dropped = GcDropped::default();
    let mut created = Vec::new();
    let mut ended: Option<Ran> = None;
    let mut failed: Option<Error> = None;
    for (r, numbers) in done {
        created.extend(numbers);
        match r {
            Ok(Ran::Outputs(o, gc)) => {
                outputs.extend(o);
                dropped.versions = dropped.versions.saturating_add(gc.versions);
            }
            Ok(other) => ended = ended.or(Some(other)),
            Err(Fail::Input(c)) => ended = ended.or(Some(Ran::Corrupt(c))),
            Err(Fail::Other(e)) => failed = failed.or(Some(e)),
            Err(Fail::Stopped) => {}
        }
    }
    if let Some(e) = failed {
        return Err(e);
    }
    if let Some(r) = ended {
        remove_outputs(job, &created)?;
        return Ok(r);
    }
    Ok(Ran::Outputs(outputs, dropped))
}
