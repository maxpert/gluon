//! How [`Options::memory_budget`](crate::Options::memory_budget) is divided.
//!
//! At open the budget is split into fixed shares. Options whose shares do not
//! fit are refused. [`Db::memory_usage`](crate::Db::memory_usage) reports the
//! limit and the live bytes of each.
//!
//! | Share | Limit | What is charged to it |
//! |---|---|---|
//! | memtables | `memtable_bytes × (max_imms + 1)` | the active memtable and those waiting for their flush |
//! | block cache | `block_cache_bytes` | the block cache, and the entry cache if it is on |
//! | background | [`background_reserve`] | the buffers of flushes and compactions |
//! | metadata | the rest, at least [`MIN_METADATA_BYTES`] | table filters and indexes, and what iterators hold |
//!
//! A write waits while the memtables' share is full. The metadata share is kept
//! by dropping the metadata of tables that are not in use;
//! [`MemoryUsage::over`] is set while those in use need more than the share. The
//! store then still keeps a few kilobytes for each of the other tables, up to an
//! eighth of the share, so that reads need not open them again.
//!
//! An iterator does not keep a memtable after its flush: it reads on in the
//! table the flush wrote. It does keep the tables it reads, also after a
//! compaction replaced them. Once the flushed memtables that readers keep take
//! as much as the memtables' share, [`Db::iter`](crate::Db::iter) returns
//! `OverBudget`.
//!
//! The tables that iterators keep loaded have no such bound. From its first seek
//! until it drops, an iterator keeps the filters and indexes of its L0 tables in
//! memory. Many positioned iterators, opened across many flushes, can so take
//! the metadata share past its limit. [`MemoryUsage::over`] is then set, and
//! reads get slower but stay correct.

// Implementation notes.
//
// `Options::memory_budget` is split at open into fixed shares: the
// memtables, the block cache, a background reserve for flush and
// compaction working buffers, and table metadata (the rest, at least
// 16 MiB). [`Db::memory_usage`](crate::Db::memory_usage) reports each
// share's limit and live bytes.
//
// # The shares
//
// | Share | Limit | Live bytes | Bounded by |
// |---|---|---|---|
// | memtables | `memtable_bytes × (max_imms + 1)` | every memtable's own charge (an estimate), from its first insert until its flush installs (the flush retires it, and a reader that still holds it holds reader-held bytes, below), sealed ones included; the WAL record buffer while it holds a record over 64 KiB (`wal::BufferCharge`) | the write path: a write waits while the live bytes plus its batch's charge exceed the limit |
// | block cache | `block_cache_bytes` | the cache's own charge | the cache |
// | background | [`background_reserve`] | the table builders' working buffers | the formula (measured by `tests/memory_budget_reserve.rs`) |
// | metadata | the rest, at least 16 MiB | per open table: its filter, index, note, range tombstones and dictionaries, plus a fixed overhead (`table_cache::TABLE_OVERHEAD`); and the index and filter that a flush or a merge of frames is writing; reader-held bytes | the table cache, which evicts; `over` reports what it cannot ("Two bounds" in `table_cache.rs`) |
//
// A compaction that runs in parts (`compaction::parts`) may hold more than its
// term of the background share. It charges the difference to the metadata share
// before it starts ([`parts_need`], [`parts_loan`]), so the budget holds, but
// the background share's live bytes may then pass its limit.
//
// # The ledger
//
// `Ledger` holds the limits and the live counters. Each structure
// charges itself: a memtable on every insert and releases its total when
// dropped; a table on open and on drop (`Charge`); a table builder as
// its buffers grow. The counters are atomics, so `memory_usage` takes no
// engine lock.
//
// # Reader-held bytes
//
// What a reader holds across calls is charged to the metadata share
// (through the table cache's make-room path, as `MetaCharge` grows, so the
// cache evicts rather than let the share pass its limit; if these bytes and
// the other ones it cannot evict pass the limit by themselves, it still keeps
// shells of up to an eighth of the limit, `table_cache::SHELL_PART`):
//
// - **retired memtables:** a flushed memtable leaves the memtables share
//   when the flush installs the version that drops it
//   (`Memtable::retire`), and is charged as reader-held (`ReaderCharge`)
//   until its last holder drops it. So writers never wait on a memtable
//   that a reader holds. These bytes are also counted apart
//   (`Ledger::reader_memtables`). A `DbIter` holds none: the flush hands it
//   the table instead (`MemCell`). The cache evicts for them only while a
//   `VersionPin` lives. Else only calls in progress hold the memtable: its
//   bytes count as pending (freed when the last call lets go), because the
//   tables evicted for them would be loaded again at once, by the very reads
//   that run meanwhile;
// - **replaced tables:** once a compaction replaced an L0 table, it is evicted
//   as any other, though a long-lived reader's version still names it. But
//   from its first seek an iterator's merge keeps every L0 table of its version
//   loaded until the iterator drops. A replaced table is charged as any table is;
// - **buffers:** a `DbIter`'s read-ahead, entry and memtable-cursor
//   buffers, a `MetaCharge` updated when their capacity changes.
//
// `Db::iter` refuses (`OverBudget`) once the retired memtables readers hold
// reach the memtables share's limit (`Core::reader_held`). Replaced tables do
// not count: with small memtables, the metadata of the few that calls in
// progress hold can pass that limit with no iterator open. So nothing bounds
// what positioned iterators keep loaded: many of them, opened across many
// flushes, can take the metadata share past its limit. `MemoryUsage::over`
// reports it; reads get slower but stay correct.

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use crate::db::Options;
use crate::error::{Error, Result};
use crate::table_base::scan::READAHEAD_PAGES;
use crate::table_cache::{MetaCharge, TableCache};

const MIB: u64 = 1 << 20;

/// The smallest [`Options::memory_budget`] a store opens with: 256 MiB.
pub const MIN_MEMORY_BUDGET: u64 = 256 * MIB;

/// The smallest metadata share: 16 MiB.
pub const MIN_METADATA_BYTES: u64 = 16 * MIB;

/// One share of the memory budget: its limit, fixed at open, and the bytes
/// the structures it covers hold now.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Share {
    /// The share's size in bytes, fixed at open.
    pub limit: u64,
    /// Live bytes charged to the share now.
    pub live: u64,
}

/// Live memory per share.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct MemoryUsage {
    /// `Options::memory_budget`: the sum of every share's limit.
    pub budget: u64,
    /// The memtable and the sealed memtables:
    /// `memtable_bytes × (max_imms + 1)`.
    pub memtables: Share,
    /// The block cache: `block_cache_bytes`.
    pub block_cache: Share,
    /// The reserve for flush and compaction working buffers.
    pub background: Share,
    /// Table metadata (filters, indexes, notes, range tombstones, dictionaries):
    /// the rest of the budget, at least 16 MiB.
    pub metadata: Share,
    /// Metadata's live bytes exceed its limit: the tables that cannot
    /// be evicted (L0's, and those a read or a compaction holds) need more
    /// than the share, or iterators hold that much. Tables that could be
    /// evicted then keep at most about an eighth of the limit beyond it, in
    /// their smallest form. It can stay set after the last of those lets go,
    /// until metadata next grows. Or, for a moment, a memtable just flushed
    /// that a call in progress still holds: its bytes count here until the call
    /// ends, and no table is evicted for them.
    pub over: bool,
    /// The metadata charge every table the current version holds loaded
    /// would take in its Full form: a Full table's charge; a shell's, its
    /// exact Full charge once a region read learned it (a demotion, or a
    /// load or promotion that read the region and did not keep it), else its
    /// footer's estimate (implied bytes, keys and overhead). More than
    /// `metadata.limit` means the store pages its metadata
    /// ([`Db::table_cache_stats`](crate::Db::table_cache_stats) counts the
    /// pages).
    pub metadata_wanted: u64,
    /// Compactions refused at the range tombstone carry since the store
    /// opened: the merged fragments' charge did not fit the background
    /// share, or `merge` returned `TooLarge`. Each ended before it created
    /// an output, with `OverBudget`, and did not poison the store.
    pub carry_refusals: u64,
    /// Compaction picks refused since the store opened because their inputs
    /// include a table the store has isolated as corrupt (`Db::bad_tables`).
    /// None poisoned the store.
    pub corrupt_refusals: u64,
}

// ---------------------------------------------------------------------------
// The background reserve

/// The measured worst-case entry: a 16-byte key and a 16-byte value. Smaller
/// entries put more keys into a table of the same size; see
/// [`background_reserve`].
const TINY_KEY: u64 = 16;
const TINY_VALUE: u64 = 16;

/// What compaction's output-size estimate counts for a tiny entry: key,
/// value and its 16-byte overhead (`compaction::ENTRY_OVERHEAD`). An
/// output cut at `table_bytes` holds at most `table_bytes / 48` tiny keys,
/// plus the one key the cut waits for.
const TINY_OUTPUT_ENTRY: u64 = TINY_KEY + TINY_VALUE + crate::compaction::ENTRY_OVERHEAD;

/// Filter-hash bytes a compaction output keeps per distinct key.
const HASH_BYTES: u64 = 8;

/// A table builder's file write buffer (`StdFs` buffers up to 1 MiB).
const WRITE_BUFFER: u64 = MIB;

/// Per job, besides its builder and its write buffer: the manifest edit and the
/// version copy that an install makes, and
///
/// - in a flush, the memtable's cursor. A refill copies at most 64 entries, stops
///   once it has 256 KiB and leaves a value over 64 KiB in the memtable, so it
///   copies under 321 KiB. The buffers keep the room they grew to, which is more;
/// - in a merge, the chunk of hashes being filled
///   ([`crate::table_base::sink::HASH_CHUNK`] × 8 bytes), the current key, and a
///   step of a long value on its way (`compaction::frames::STEP`, 256 KiB).
const JOB_FIXED: u64 = 512 << 10;

/// What the sum of a merge's parts ([`compaction_base`]) has for each input: a page
/// (read into a buffer that an uncached `StdFs` aligns, up to 8 KiB more) and its key
/// buffers. It leaves out the pages that an input reads ahead, which [`input_held`]
/// has.
const HEAD_COST: u64 = (4 << 10) + (8 << 10) + 512;

/// The most that one input of a merge holds, if it reads `read_pages` pages ahead:
/// those, its unpacked key block and its value block.
fn input_held(read_pages: u64) -> u64 {
    read_pages
        .saturating_mul(crate::page::PAGE_SIZE as u64)
        .saturating_add(36 << 10)
}

/// The reserve for one flush: the job's fixed buffers and its builder. The
/// flush keeps no per-key buffer: its filter's hashes are read back from
/// the memtable at the end (`Memtable::for_each_key_hash`), and the index
/// and filter it builds are the new table's metadata, which the metadata
/// share has room for. So a flush's reserve does not grow with the memtable.
fn flush_reserve(o: &Options) -> u64 {
    flush_base(o).saturating_add(encode_term(o, true))
}

/// [`flush_reserve`] without the encode term (compression off).
fn flush_base(o: &Options) -> u64 {
    JOB_FIXED
        .saturating_add(WRITE_BUFFER)
        .saturating_add(range_del_flush_extra(o.memtable_range_del_cap()))
        .saturating_add(frames_held(o, usize::from(o.compression.threads)))
}

/// How many of `threads` encode threads one of `parts` parts of a merge keeps busy
/// with frames: its share, and at most half of them. A merge also holds the key hashes
/// of a whole output, which a flush does not. With all threads at work the default
/// store with a block cache of 16 MiB would not fit the smallest budget.
pub(crate) fn part_encoders(threads: usize, parts: usize) -> usize {
    (threads / parts.max(2)).max(1)
}

/// What the builder of a table holds
/// ([`held_most`](crate::frame::writer::held_most)): its lots, packed and unpacked.
/// The encoders are in the encode term. The index entries, the note and the filter
/// are in neither: a flush or a merge charges them to the metadata share while it
/// runs.
fn frames_held(o: &Options, encoders: usize) -> u64 {
    let encoders = if o.compression.is_on() {
        encoders.max(1)
    } else {
        0
    };
    crate::frame::writer::held_most(encoders) as u64
}

/// What one job that builds a table adds with compression on
/// ([`CompressionOptions::is_on`]); 0 with it off. A function of the options
/// alone:
///
/// ```text
/// encode term = (threads + 1) × ENCODER_CONTEXT_BYTES   the workers' and the job's own context
///   with dictionaries (`dict`):
///             + PREFIX_BUFFER_BYTES                      4 MiB + 256 KiB of whole entries
///             + ENC_DICT_BYTES                           the EncoderDict and the builder's copy
///             + TRAINER_BYTES                            the trainer while it runs
/// ```
///
/// While the trainer runs it also holds a copy of its samples (up to 4 MiB, see
/// [`TRAINER_BYTES`]), which is not in the term: there is no builder yet then, and
/// its room and that of the contexts carry the copy, also with one thread.
///
/// The flush term holds it once, and so does the sum that the compaction term is
/// at least ([`compaction_reserve`]): each job has one output open. A compaction
/// decodes its packed inputs with the dictionaries that their tables hold, so it adds
/// nothing here.
///
/// [`CompressionOptions::is_on`]: crate::compress::CompressionOptions::is_on
/// [`TRAINER_BYTES`]: crate::compress::TRAINER_BYTES
fn encode_term(o: &Options, dict: bool) -> u64 {
    use crate::compress as c;
    if !o.compression.is_on() {
        return 0;
    }
    let threads = u64::from(o.compression.threads);
    let mut t = threads
        .saturating_add(1)
        .saturating_mul(c::ENCODER_CONTEXT_BYTES);
    if dict {
        t = t
            .saturating_add(c::PREFIX_BUFFER_BYTES)
            .saturating_add(c::ENC_DICT_BYTES)
            .saturating_add(c::TRAINER_BYTES);
    }
    t
}

/// The largest derived `memtable_range_del_bytes`: the flush term's fixed part
/// covers the range tombstone work of a list up to it.
const RANGE_DEL_DERIVED_MAX: u64 = 256 << 10;

/// An upper bound on what a flush charges for its memtable's range tombstone
/// list (`db::flush_range_dels`: `compaction::flush_list_bound` of the list's
/// totals) when the list's leaves take at most `list_bytes` bytes
/// (`MemFrags::bytes()`, which the memtable cap bounds).
///
/// A leaf of `m` fragments takes at least `28m + 8q + k` bytes (a head
/// lane, three offsets and a `newest` lane per fragment, its `q`
/// sequences and `k` bound bytes; `q >= m`), so a list whose leaves take
/// `B` bytes has `N <= B/36` fragments and `8Q + K <= B - 28N`. The flat
/// list's bound (`compaction::list_bound`: columns `8·heads(N) + 28N + 8 +
/// 8Q + K`, fence at most `24.8N + 80·levels + 1032 + K/17`) is then at
/// most `33.3N + 88·levels + 1168 + (18/17)·B`, so the flush's two lists
/// and prune's column (`8N`) take at most `4.2·B + 3.6 KiB` (at most 7
/// levels below 2^28 fragments). `range_del_flush_bound_covers_lists`
/// (`compaction.rs`) checks it on adversarial lists.
#[doc(hidden)]
pub fn range_del_flush_bytes(list_bytes: u64) -> u64 {
    list_bytes
        .saturating_mul(9)
        .div_ceil(2)
        .saturating_add(4 << 10)
}

/// What the flush term adds for a list cap above the largest derived one:
/// the range tombstone work's bound at `cap` less its bound at
/// [`RANGE_DEL_DERIVED_MAX`], which the term's fixed part (its write
/// buffer and fixed buffers, which no builder charges) covers. 0 for every
/// derived cap, so the defaults are unchanged.
fn range_del_flush_extra(cap: u64) -> u64 {
    range_del_flush_bytes(cap).saturating_sub(range_del_flush_bytes(RANGE_DEL_DERIVED_MAX))
}

/// The reserve for one compaction, whose outputs have dictionaries if `dict` (and
/// compression is on). It is the larger of two counts, for a merge of as many inputs as
/// writes allow ([`merge_heads`]):
///
/// - the sum of its parts ([`compaction_base`]) and the encode term. It adds buffers
///   that are never there at the same time, and the contexts of the encoders, which the
///   flush term has too. But it has little for each input. It is the larger one with
///   compression and few inputs, or many threads;
/// - what the merge holds at once, in one part ([`parts_need`]). It has all that an
///   input reads ahead, and is the larger one with many inputs.
fn compaction_reserve(o: &Options, dict: bool) -> u64 {
    let on = o.compression.is_on();
    let at_once = parts_need(
        on.then_some((dict, o.compression.threads.into())),
        1,
        merge_heads(o),
        READAHEAD_PAGES,
        output_key_limit(o.table_bytes),
        Waits::Never,
    );
    compaction_base(o)
        .saturating_add(encode_term(o, dict))
        .max(at_once)
}

/// The input sources a compaction's reserve holds a merge head for.
pub(crate) fn merge_heads(o: &Options) -> u64 {
    (o.l0_stop() as u64)
        .saturating_add(o.max_imms as u64)
        .saturating_add(1)
}

/// The parts of a compaction, without the encode term: the job's fixed buffers and its
/// builder; [`HEAD_COST`] for each input source (every L0 table: L0 holds at most the
/// stop trigger's tables plus the sealed memtables flushed while writes stall; and
/// the level below); and the output's filter hashes, one per distinct key of an output
/// cut at `table_bytes`, at most `output_key_limit` keys (at least one hash chunk). The
/// output's index and filter are its metadata, as for a flush.
fn compaction_base(o: &Options) -> u64 {
    let heads = merge_heads(o);
    let keys = output_key_limit(o.table_bytes);
    JOB_FIXED
        .saturating_add(WRITE_BUFFER)
        .saturating_add(heads.saturating_mul(HEAD_COST))
        .saturating_add(keys.saturating_mul(HASH_BYTES))
        .saturating_add(frames_held(
            o,
            part_encoders(o.compression.threads.into(), 1),
        ))
}

/// What the first buffer of a file being written holds: an output that has written
/// nothing yet has no more.
const FILE_START: u64 = 64 << 10;

/// What one part of a split compaction holds besides its write buffer, its
/// merge heads, its step of a long value and its output's hashes: the hash chunk
/// being filled and the current key.
const PART_FIXED: u64 = 192 << 10;

/// The pages that each of `parts` parts of one compaction reads ahead, of the
/// `read_pages` that one merge does.
pub(crate) fn part_read_pages(read_pages: u64, parts: u64) -> u64 {
    (read_pages / parts.max(1)).max(1)
}

/// The keys whose hashes each of `parts` parts of a merge may hold with no
/// regard to the others, if there is no room for the `keys` of a full output in every
/// part. For more it needs the turn ([`crate::compaction`], `encode::Shared::turn`),
/// which one part has at a time.
///
/// With `(parts - 1) / parts` of the keys, parts that are apart by the same distance
/// follow each other without a wait. It is four fifths of that: `keys` is an eighth
/// more than the inputs promise, and a short wait is better than a part less.
pub(crate) fn turn_keys(keys: u64, parts: u64) -> u64 {
    let parts = parts.max(1);
    (u128::from(keys) * u128::from(4 * (parts - 1)) / u128::from(5 * parts)) as u64
}

/// The bytes in which a part of a merge reads a value of more than that, if
/// it reads `read_pages` pages ahead: as much, in whole pieces, and at most `most`.
pub(crate) fn part_step(read_pages: u64, most: usize) -> usize {
    let ahead = read_pages.saturating_mul(crate::page::PAGE_SIZE as u64);
    let ahead = usize::try_from(ahead).unwrap_or(usize::MAX).min(most);
    ahead.next_multiple_of(crate::frame::PIECE)
}

/// What the parts of a merge wait for each other for: what only the one that
/// has the turn may hold (`encode::Shared::turn`), since the room for it in every part
/// was not counted ([`parts_need`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Waits {
    /// Nothing: each has room for the most.
    Never,
    /// To train a dictionary, and to hand the first rows of an output on.
    Train,
    /// For that, and to hold the hashes of more than so many keys ([`turn_keys`]).
    Hashes(u64),
}

impl Waits {
    /// Whether a part needs the turn to train and to hand its first rows on.
    pub(crate) fn to_train(self) -> bool {
        self != Waits::Never
    }

    /// The keys whose hashes a part may hold without the turn.
    pub(crate) fn free_keys(self) -> u64 {
        match self {
            Waits::Never | Waits::Train => u64::MAX,
            Waits::Hashes(free) => free,
        }
    }
}

/// The most that `parts` parts of one compaction hold at once, each with one output of
/// at most `keys` distinct keys open and `heads` merge heads, which share a read-ahead
/// of `read_pages` pages ([`part_read_pages`]). They wait for each other as `waits` says.
///
/// `encode`: with a codec, whether the outputs have dictionaries, and the encode
/// threads, which the parts share.
///
/// What a part holds, and the buffer in the code:
///
/// | Bytes | What |
/// |---|---|
/// | [`PART_FIXED`] | the chunk of hashes being filled, the current key |
/// | `heads` × [`input_held`] | of each source: `TableIter`'s pages, its unpacked key block and value block |
/// | two steps and 48 KiB | a long value on its way: `frames::Steps`, and the pages and the piece it is read from |
/// | [`WRITE_BUFFER`] | the file's buffer |
/// | [`held_most`](crate::frame::writer::held_most) | the lots, packed and unpacked |
/// | [`ENC_DICT_BYTES`](crate::compress::ENC_DICT_BYTES) | the dictionary |
/// | 8 for each key | the hashes |
///
/// The last four are not there while it gathers the first rows of an output. It may have
/// the dictionary of the output before then, and an encoder to try it, which take their
/// room from that of the first rows (`frames::TRY_ROOM`). The part that has the turn
/// holds the most of three moments: it trains a dictionary (the first rows, a copy of
/// them and the trainer, but no builder yet), it hands the first rows to the builder, or
/// it has the hashes of all `keys`. If the parts never wait, each holds that.
///
/// Not in it, since other shares have them: the index entries, the note and the filter
/// are charged to the metadata share as they grow; and the contexts of the encode
/// threads, which flushes use too, are in the flush's term. Both jobs' terms count them,
/// and a store has them once.
pub(crate) fn parts_need(
    encode: Option<(bool, usize)>,
    parts: u64,
    heads: u64,
    read_pages: u64,
    keys: u64,
    waits: Waits,
) -> u64 {
    use crate::compaction::frames::{FIRST_HELD, STEP};
    use crate::compress as c;
    let read_pages = part_read_pages(read_pages, parts);
    let step = part_step(read_pages, STEP) as u64;
    let base = PART_FIXED
        .saturating_add(heads.saturating_mul(input_held(read_pages)))
        .saturating_add(2 * step + (48 << 10));

    let (dictionaries, threads) = encode.unwrap_or((false, 0));
    let encoders = match threads {
        0 => 0,
        n => part_encoders(n, parts as usize),
    };
    let mut writes = WRITE_BUFFER + crate::frame::writer::held_most(encoders) as u64;
    if encode.is_some() && threads == 0 {
        writes += c::ENCODER_CONTEXT_BYTES;
    }
    let of = |keys: u64| keys.saturating_mul(HASH_BYTES);
    let (mut turn, mut other) = (of(keys), of(waits.free_keys().min(keys)));
    if dictionaries {
        writes += c::ENC_DICT_BYTES;
        turn = turn.max(FIRST_HELD);
    }
    turn = turn.saturating_add(writes);
    other = other.saturating_add(writes);
    if dictionaries {
        let training = FILE_START + FIRST_HELD + c::TRAINER_BYTES + c::PREFIX_BYTES as u64;
        turn = turn.max(training);
        other = other.max(FILE_START + FIRST_HELD);
    }
    if waits == Waits::Never {
        other = turn;
    }
    parts
        .saturating_mul(base)
        .saturating_add(turn)
        .saturating_add(parts.saturating_sub(1).saturating_mul(other))
}

/// What the last merge of this process that ran in parts was counted to need.
static LAST_PARTS_NEED: AtomicU64 = AtomicU64::new(0);

pub(crate) fn note_parts_need(bytes: u64) {
    LAST_PARTS_NEED.store(bytes, Ordering::Relaxed);
}

/// The bytes that the last merge in parts at the same time was counted to hold at most,
/// over every open store. For the measurement test.
#[doc(hidden)]
pub fn last_parts_need() -> u64 {
    LAST_PARTS_NEED.load(Ordering::Relaxed)
}

/// The most a split compaction borrows from a metadata share of `metadata`
/// bytes for its parts: half of what the share has above its minimum.
pub(crate) fn parts_loan(metadata: u64) -> u64 {
    metadata.saturating_sub(MIN_METADATA_BYTES) / 2
}

/// The most distinct keys a compaction output holds: `table_bytes / 48 + 1`,
/// what an output cut at `table_bytes` holds of the measured worst case
/// (16-byte keys and values, 48 bytes an entry by the cut's estimate), and at
/// least one hash chunk (8192 keys). An output is cut at this many keys too,
/// so that entries smaller than that keep the output's filter hashes within
/// the reserve's hash term. The hashes are allocated a chunk at a time, so a
/// cut below one chunk would free nothing. For entries of 48 estimated bytes
/// or more the size cut comes first, and so does it for any output below 8192
/// keys: the cut points are unchanged for them.
pub(crate) fn output_key_limit(table_bytes: u64) -> u64 {
    (table_bytes / TINY_OUTPUT_ENTRY)
        .saturating_add(1)
        .max(crate::table_base::sink::HASH_CHUNK as u64)
}

/// The background share: the working buffers of the flush and compaction
/// jobs that can run at once.
///
/// ```text
/// flush      = 1.5 MiB + builder
///              + 4.5 × max(0, list cap − 256 KiB)
/// compaction = the larger of
///   the sum     1.5 MiB + builder + inputs × 12.5 KiB + hashes
///   at once     1.7 MiB + builder + inputs × 292 KiB + hashes
///   inputs      l0 stop + max_imms + 1
///   hashes      8 × max(table_bytes / 48 + 1, 8192)
/// reserve    = flush + compaction       every mode
/// ```
///
/// `builder` is what the builder of a table holds: 1,338,160 B without
/// compression, and with it the lots that its encoders work on. Compression also adds
/// the encoders and, with dictionaries, their training to the sum. "At once" is what a
/// merge of that many inputs holds at one time, with 64 pages read ahead of each and no
/// buffers that it frees before it needs the next. It is the larger one without
/// compression. With the other defaults and compression it is from an L0 stop of 25
/// tables (the default is 20), and each table more then takes 292 KiB.
///
/// One flush and one compaction can run at once in every mode: `Threads`
/// has a worker for each, and in `Inline` and `Manual` modes two threads
/// can each run one (`run_background_once`, `flush`, `compact` take no
/// lock that excludes the other job). A second job of the same kind waits.
///
/// 1.5 MiB is the job's file write buffer (1 MiB) and its fixed buffers
/// (512 KiB). A compaction output keeps an 8-byte
/// filter hash per distinct key, and an output is cut at
/// `max(table_bytes / 48 + 1, 8192)` keys: what fits it of the measured
/// worst case (16-byte key and value), and at least one hash chunk.
/// Defaults: 39.8 MiB (41,728,684 B); without compression 23.0 MiB
/// (24,129,808 B). The list cap is
/// `memtable_range_del_bytes` in effect: a cap above the largest derived
/// one (256 KiB) adds its range tombstone flush work's bound
/// beyond that at 256 KiB.
///
/// What a job builds that outlives it, the new table's index and filter,
/// is not in the formula: the metadata share has room for it. The builder of
/// frames charges it there as it goes. The formula depends
/// on the options only, never on the budget, and not on `memtable_bytes`
/// (a flush keeps no per-key buffer).
///
/// Entries smaller than 16 + 16 bytes are covered by the key cut
/// (`output_key_limit`). Tests measure flushes and compactions of tiny
/// entries against the terms.
///
/// Large values (over 64 KiB). Neither job holds any: they are read out of a
/// compaction's inputs or a flush's memtable in steps.
pub fn background_reserve(o: &Options) -> u64 {
    let (flush, compaction) = reserve_terms(o);
    flush.saturating_add(compaction)
}

/// The two terms of [`background_reserve`]: one flush's reserve and one
/// compaction's. For the measurement test.
#[doc(hidden)]
pub fn reserve_terms(o: &Options) -> (u64, u64) {
    (flush_reserve(o), compaction_reserve(o, true))
}

/// [`reserve_terms`] without the dictionary terms (the prefix buffer, the
/// `EncoderDict`, the trainer): the terms of a store opened in no-dictionary
/// mode. Equal to [`reserve_terms`] with compression off.
#[doc(hidden)]
pub fn reserve_terms_no_dictionary(o: &Options) -> (u64, u64) {
    (
        flush_base(o).saturating_add(encode_term(o, false)),
        compaction_reserve(o, false),
    )
}

/// The reserve terms of a store opened in `mode` (the no-dictionary terms in
/// [`WriteMode::NoDictionary`]).
///
/// [`WriteMode::NoDictionary`]: crate::compress::WriteMode::NoDictionary
pub(crate) fn reserve_terms_in(o: &Options, mode: crate::compress::WriteMode) -> (u64, u64) {
    match mode {
        crate::compress::WriteMode::NoDictionary => reserve_terms_no_dictionary(o),
        _ => reserve_terms(o),
    }
}

/// The write mode a store opens in, from the options alone: `Off` with
/// compression off; `Dictionaries` when the budget holds the full reserve;
/// `NoDictionary` when it holds the reserve without the dictionary terms only.
/// ([`Limits::of`] refuses a budget that holds neither.)
pub(crate) fn write_mode(o: &Options) -> crate::compress::WriteMode {
    use crate::compress::WriteMode;
    if !o.compression.is_on() {
        WriteMode::Off
    } else if Limits::split(o, background_reserve(o)).is_ok() {
        WriteMode::Dictionaries
    } else {
        WriteMode::NoDictionary
    }
}

/// `memtable_bytes × (max_imms + 1)`, or `None` if it overflows `u64`.
pub(crate) fn memtables_share(o: &Options) -> Option<u64> {
    (o.memtable_bytes as u64).checked_mul((o.max_imms as u64).checked_add(1)?)
}

// ---------------------------------------------------------------------------
// The shares at open

/// The limits fixed at open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Limits {
    pub budget: u64,
    pub memtables: u64,
    pub block_cache: u64,
    pub background: u64,
    pub metadata: u64,
}

impl Limits {
    /// Splits `o.memory_budget` into the shares, or says why it cannot:
    /// below 256 MiB, or memtables + block cache + background + 16 MiB
    /// over the budget (or over `u64`). The refusal names every share and
    /// its size in bytes.
    ///
    /// With compression on, a budget that does not hold the full reserve but
    /// holds the reserve without the dictionary terms opens in no-dictionary
    /// mode, its background share those terms' sum ([`write_mode`]); one that
    /// holds neither is refused, naming the budget needed.
    pub(crate) fn of(o: &Options) -> Result<Limits> {
        let full = Limits::split(o, background_reserve(o));
        if full.is_ok() || !o.compression.is_on() || o.memory_budget < MIN_MEMORY_BUDGET {
            return full;
        }
        let (f, c) = reserve_terms_no_dictionary(o);
        let lean = f.saturating_add(c);
        Limits::split(o, lean).map_err(|e| {
            let need = memtables_share(o)
                .map(|m| {
                    m.saturating_add(o.block_cache_bytes)
                        .saturating_add(lean)
                        .saturating_add(MIN_METADATA_BYTES)
                })
                .unwrap_or(u64::MAX);
            let e = match e {
                Error::InvalidArgument(m) => m,
                other => other.to_string(),
            };
            Error::InvalidArgument(format!(
                "{e}; with compression on the store needs a memory_budget of at least \
                 {need} B (its shares with the background reserve of no-dictionary mode, \
                 {lean} B; the full reserve is {} B)",
                background_reserve(o)
            ))
        })
    }

    /// The shares of `o.memory_budget` with a background share of
    /// `background`, or why they do not fit.
    fn split(o: &Options, background: u64) -> Result<Limits> {
        let budget = o.memory_budget;
        if budget < MIN_MEMORY_BUDGET {
            return Err(Error::InvalidArgument(format!(
                "memory_budget {budget} B is below the minimum {MIN_MEMORY_BUDGET} B (256 MiB)"
            )));
        }
        let block_cache = o.block_cache_bytes;
        let refuse = |memtables: Option<u64>| {
            let mem = match memtables {
                Some(m) => format!("{m} B"),
                None => "over 2^64 B".to_string(),
            };
            Err(Error::InvalidArgument(format!(
                "the memory shares do not fit memory_budget {budget} B: memtables {mem} \
                 (memtable_bytes {} × (max_imms {} + 1)) + block cache {block_cache} B + \
                 background {background} B + metadata at least {MIN_METADATA_BYTES} B",
                o.memtable_bytes, o.max_imms
            )))
        };
        let Some(memtables) = memtables_share(o) else {
            return refuse(None);
        };
        let fixed = memtables
            .checked_add(block_cache)
            .and_then(|s| s.checked_add(background));
        let metadata = match fixed.and_then(|f| budget.checked_sub(f)) {
            Some(m) if m >= MIN_METADATA_BYTES => m,
            _ => return refuse(Some(memtables)),
        };
        // A test knob: cap the share at `min(remainder, value)`, possibly
        // below the floor; the remainder left over stays unallocated.
        let metadata = match o.metadata_limit {
            Some(cap) => metadata.min(cap),
            None => metadata,
        };
        Ok(Limits {
            budget,
            memtables,
            block_cache,
            background,
            metadata,
        })
    }
}

// ---------------------------------------------------------------------------
// The ledger

/// Which share a [`Charge`] counts against.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    Metadata,
    Background,
}

/// The live counters of one store, and its limits.
///
/// The memtables counter also wakes writers waiting for room
/// ([`Ledger::wait_for_memtables`]): a memtable's drop releases its charge
/// and notifies them. The `room` mutex is a leaf of the lock order: it is
/// taken under the writer mutex or the state lock, and nothing is taken
/// under it.
pub(crate) struct Ledger {
    pub limits: Limits,
    memtables: AtomicU64,
    metadata: AtomicU64,
    background: AtomicU64,
    /// The most the background share held at once.
    background_peak: AtomicU64,
    /// Retired memtables readers still hold, also counted in `metadata`.
    reader_memtables: AtomicU64,
    /// What the store holds from its open to its close, also counted in `metadata`.
    fixed: AtomicU64,
    room: Mutex<()>,
    freed: Condvar,
}

impl fmt::Debug for Ledger {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Ledger")
            .field("limits", &self.limits)
            .field("memtables", &self.memtables())
            .field("metadata", &self.metadata.load(Ordering::Relaxed))
            .field("background", &self.background.load(Ordering::Relaxed))
            .field("reader_memtables", &self.reader_memtables())
            .finish()
    }
}

impl Ledger {
    pub(crate) fn new(limits: Limits) -> Ledger {
        Ledger {
            limits,
            memtables: AtomicU64::new(0),
            metadata: AtomicU64::new(0),
            background: AtomicU64::new(0),
            background_peak: AtomicU64::new(0),
            reader_memtables: AtomicU64::new(0),
            fixed: AtomicU64::new(0),
            room: Mutex::new(()),
            freed: Condvar::new(),
        }
    }

    /// The memtables' live bytes.
    pub(crate) fn memtables(&self) -> u64 {
        self.memtables.load(Ordering::Acquire)
    }

    /// Whether a write of `bytes` must wait for memtable bytes to be
    /// freed: they would take the memtables over their share, and some
    /// memtable holds bytes. With none, any write is admitted, so a batch
    /// larger than the whole share (which `max_batch_bytes` allows when
    /// the share is small) goes in alone instead of waiting forever; the
    /// share is then over by that batch until its memtable is flushed.
    pub(crate) fn memtables_over(&self, bytes: u64) -> bool {
        let live = self.memtables();
        live > 0 && live.saturating_add(bytes) > self.limits.memtables
    }

    /// The most the memtables may hold when they borrow: their share plus the
    /// metadata share's unused bytes, `memtables + (metadata limit - metadata
    /// live)`. Never the block cache's or the background reserve's, so every
    /// live byte stays within the budget. A replay ([`Ledger::replay_over`])
    /// and a single batch (refused at write time above this) borrow it.
    pub(crate) fn memtables_headroom(&self) -> u64 {
        let unused = self
            .limits
            .metadata
            .saturating_sub(self.metadata.load(Ordering::Relaxed));
        self.limits.memtables.saturating_add(unused)
    }

    /// Whether a WAL replay must flush: the memtables, with the raw segment
    /// the replay holds, are over [`Ledger::memtables_headroom`].
    ///
    /// A replay may borrow the metadata share's slack: the store has only
    /// opened its tables, whose metadata is charged already. The memtables
    /// share bounds the memtables a log was written with, but this check
    /// also counts the segment being read (up to `wal_segment_bytes` of raw
    /// bytes), so even a log written under the same options can pass it at
    /// its last segment ends: then open writes one extra L0 table, and
    /// nothing is lost. Beyond that it flushes only when the memtables
    /// shrank or a damaged manifest put the floor back. An excess left
    /// after open is flushed by the write path (Inline), the workers
    /// (Threads) or `run_background_once` (Manual).
    pub(crate) fn replay_over(&self) -> bool {
        self.memtables() > self.memtables_headroom()
    }

    /// A memtable insert.
    pub(crate) fn charge_memtable(&self, bytes: u64) {
        self.memtables.fetch_add(bytes, Ordering::AcqRel);
    }

    /// A memtable's drop, or its retirement: releases its charge and wakes
    /// waiting writers.
    pub(crate) fn release_memtable(&self, bytes: u64) {
        self.memtables.fetch_sub(bytes, Ordering::AcqRel);
        self.wake();
    }

    /// Releases a memtables charge taken and released under the writer mutex
    /// (the WAL record buffer's). A waiting writer holds that mutex, so there
    /// is none to wake.
    pub(crate) fn release_unwaited(&self, bytes: u64) {
        self.memtables.fetch_sub(bytes, Ordering::AcqRel);
    }

    /// Wakes every writer waiting for room (a memtable dropped, or the
    /// store was poisoned). Taking the lock first means a waiter that
    /// checked the counter under it is already waiting.
    pub(crate) fn wake(&self) {
        drop(self.room.lock().unwrap_or_else(PoisonError::into_inner));
        self.freed.notify_all();
    }

    /// Waits until `bytes` more fit the memtables share, or `stop()`
    /// (the store is poisoned) says to give up, which is `Poisoned`.
    pub(crate) fn wait_for_memtables(&self, bytes: u64, stop: impl Fn() -> bool) -> Result<()> {
        let mut g = self.room.lock().unwrap_or_else(PoisonError::into_inner);
        while self.memtables_over(bytes) {
            if stop() {
                return Err(Error::Poisoned);
            }
            g = self.freed.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
        Ok(())
    }

    fn counter(&self, kind: Kind) -> &AtomicU64 {
        match kind {
            Kind::Metadata => &self.metadata,
            Kind::Background => &self.background,
        }
    }

    /// The most the background share has held at once since this ledger
    /// was made (an open's `RecoveryReport::background_peak`).
    pub(crate) fn background_peak(&self) -> u64 {
        self.background_peak.load(Ordering::Relaxed)
    }

    /// Adds `bytes` to `kind`, raising the background peak.
    fn add(&self, kind: Kind, bytes: u64) {
        let was = self.counter(kind).fetch_add(bytes, Ordering::Relaxed);
        if kind == Kind::Background {
            self.background_peak
                .fetch_max(was.saturating_add(bytes), Ordering::Relaxed);
        }
        #[cfg(test)]
        if kind == Kind::Metadata {
            tests::note_metadata(was.saturating_add(bytes));
        }
    }

    /// Adds `bytes` to `kind` only if `kind`'s live bytes, less the bytes
    /// `pending` counts as freed, stay within `limit` after it: one
    /// compare-and-swap loop, no lock ([`Charge::try_grow`]). Returns whether
    /// it added. The count stays exact either way.
    fn add_within(&self, kind: Kind, bytes: u64, limit: u64, pending: &AtomicU64) -> bool {
        let c = self.counter(kind);
        loop {
            // The live count first, then `pending` (as `make_room` reads
            // them): a charge's drop lowers `pending` before its live
            // bytes, so bytes freed in between count as live, never as
            // freed twice.
            let cur = c.load(Ordering::SeqCst);
            seam();
            let less = pending.load(Ordering::SeqCst);
            let Some(next) = cur.checked_add(bytes) else {
                return false;
            };
            if next.saturating_sub(less) > limit {
                return false;
            }
            if c.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                if kind == Kind::Background {
                    self.background_peak.fetch_max(next, Ordering::Relaxed);
                }
                #[cfg(test)]
                if kind == Kind::Metadata {
                    tests::note_metadata(next);
                }
                return true;
            }
        }
    }

    /// The retired memtables readers still hold, part of the metadata share's
    /// live bytes.
    pub(crate) fn reader_memtables(&self) -> u64 {
        self.reader_memtables.load(Ordering::Acquire)
    }

    /// Charges `bytes` of metadata that the store holds until it closes.
    pub(crate) fn fixed_charge(self: &Arc<Self>, bytes: u64) -> Charge {
        self.fixed.fetch_add(bytes, Ordering::Relaxed);
        Charge::new(self, Kind::Metadata, bytes)
    }

    /// The bytes of every [`Ledger::fixed_charge`].
    pub(crate) fn fixed(&self) -> u64 {
        self.fixed.load(Ordering::Relaxed)
    }

    /// The live bytes of the shares this ledger counts: (memtables,
    /// background, metadata). Acquire, so a caller that then reads the
    /// table cache's pending count sees it lowered whenever it sees the
    /// charge's drop (`TableCache::make_room`; see `Drop for Charge`).
    pub(crate) fn live(&self) -> (u64, u64, u64) {
        (
            self.memtables(),
            self.background.load(Ordering::Acquire),
            self.metadata.load(Ordering::Acquire),
        )
    }
}

/// Bytes charged to one share while this lives; released on drop.
#[derive(Debug)]
pub(crate) struct Charge {
    ledger: std::sync::Arc<Ledger>,
    kind: Kind,
    bytes: u64,
}

impl Charge {
    /// Charges `bytes` to `kind`.
    pub(crate) fn new(ledger: &std::sync::Arc<Ledger>, kind: Kind, bytes: u64) -> Charge {
        ledger.add(kind, bytes);
        Charge {
            ledger: std::sync::Arc::clone(ledger),
            kind,
            bytes,
        }
    }

    /// Makes the charge `bytes`.
    pub(crate) fn set(&mut self, bytes: u64) {
        if bytes >= self.bytes {
            self.ledger.add(self.kind, bytes - self.bytes);
        } else {
            self.ledger
                .counter(self.kind)
                .fetch_sub(self.bytes - bytes, Ordering::Relaxed);
        }
        self.bytes = bytes;
    }

    /// Grows the charge to `bytes` only if its share's live bytes, less
    /// the bytes `pending` counts as freed, stay within `limit` after the
    /// growth (`MetaCharge`'s growth without the cache lock when the share has
    /// room). Returns whether it grew; if not, nothing changed. A charge at or
    /// above `bytes` is set as [`Charge::set`] would.
    pub(crate) fn try_grow(&mut self, bytes: u64, limit: u64, pending: &AtomicU64) -> bool {
        if bytes <= self.bytes {
            self.set(bytes);
            return true;
        }
        let grew = self
            .ledger
            .add_within(self.kind, bytes - self.bytes, limit, pending);
        if grew {
            self.bytes = bytes;
        }
        grew
    }

    /// Grows the charge to `bytes` when the growth needs room made by
    /// eviction (cache lock held by the caller): `make_room(extra)` evicts
    /// until `extra` more bytes fit the share, less the bytes `pending`
    /// counts as freed, and returns whether they fit; `false` means
    /// evicting cannot make it fit (`TableCache::make_room`). The growth is
    /// then added with [`Charge::try_grow`]'s check, so the share is never
    /// over its limit, not even for a moment, while evicting could keep it
    /// within. If a lock-free growth elsewhere took the room first, the check
    /// fails and room is made again. Only when evicting cannot help is the
    /// growth charged regardless (tables held or pinned, and what readers
    /// hold, past the share).
    pub(crate) fn grow_locked(
        &mut self,
        bytes: u64,
        limit: u64,
        pending: &AtomicU64,
        mut make_room: impl FnMut(u64) -> bool,
    ) {
        loop {
            let fits = make_room(bytes.saturating_sub(self.bytes));
            seam();
            if self.try_grow(bytes, limit, pending) {
                return;
            }
            if !fits {
                self.set(bytes);
                return;
            }
        }
    }
}

/// A point where a unit test runs a step of another thread by hand
/// (the racy interleavings of the lock-free growth). Nothing outside unit
/// tests. The table cache's fit checks reach it too, between a decision and
/// its charge.
#[inline(always)]
pub(crate) fn seam() {
    #[cfg(test)]
    tests::run_seam();
}

/// Runs `f` at the next [`seam`] this thread reaches, once (unit tests
/// only; the table cache's race tests).
#[cfg(test)]
pub(crate) fn at_seam(f: impl FnOnce() + 'static) {
    tests::at_seam(f);
}

/// The most the metadata share's live bytes reached at an addition on this
/// thread since the last call, which resets it (unit tests only; a sampler of
/// every moment the share grows, so no window inside a demotion goes unseen).
#[cfg(test)]
pub(crate) fn take_metadata_peak() -> u64 {
    tests::take_metadata_peak()
}

impl Drop for Charge {
    fn drop(&mut self) {
        // Release: a reader whose load sees this decrement also sees every
        // write before it, such as `MetaCharge::drop` lowering the table
        // cache's pending count, so the freed bytes are never counted
        // twice (`Ledger::add_within`, `TableCache::make_room`).
        self.ledger
            .counter(self.kind)
            .fetch_sub(self.bytes, Ordering::Release);
    }
}

// ---------------------------------------------------------------------------
// Reader-held charges

/// A retired memtable's charge (see "Reader-held bytes" in the module
/// docs): a metadata charge whose growth makes room in the table cache
/// ([`MetaCharge::set`]), also counted in [`Ledger::reader_memtables`].
/// Released on drop.
#[derive(Debug)]
pub(crate) struct ReaderCharge {
    /// Released as the field drops, after `drop` has lowered the
    /// reader-held count, so the reader-held bytes never exceed what
    /// `metadata` counts for them.
    meta: MetaCharge,
    ledger: Arc<Ledger>,
    bytes: u64,
}

impl ReaderCharge {
    /// A charge of 0 to `ledger`, whose growth makes room in `room`.
    pub(crate) fn new(ledger: &Arc<Ledger>, room: Option<&Arc<TableCache>>) -> ReaderCharge {
        ReaderCharge {
            meta: MetaCharge::new(ledger, room),
            ledger: Arc::clone(ledger),
            bytes: 0,
        }
    }

    /// Charges `bytes`, once, for a memtable that only calls in progress
    /// hold: live until the drop, but counted as pending, so no table is
    /// evicted for them ([`TableCache::make_room`]). Live first, then pending:
    /// a growth that sees the pending bytes and not the live ones fails its
    /// compare-and-swap on the live count (`Ledger::add_within`).
    pub(crate) fn set_passing(&mut self, bytes: u64) {
        debug_assert_eq!(self.bytes, 0);
        self.meta.set_raw(bytes);
        self.meta.mark_pending();
        self.ledger
            .reader_memtables
            .fetch_add(bytes, Ordering::AcqRel);
        self.bytes = bytes;
    }

    /// Makes the charge `bytes`: the metadata share first when it grows,
    /// the reader-held count first when it shrinks.
    pub(crate) fn set(&mut self, bytes: u64) {
        let c = &self.ledger.reader_memtables;
        if bytes >= self.bytes {
            self.meta.set(bytes);
            c.fetch_add(bytes - self.bytes, Ordering::AcqRel);
        } else {
            c.fetch_sub(self.bytes - bytes, Ordering::AcqRel);
            self.meta.set(bytes);
        }
        self.bytes = bytes;
    }
}

impl Drop for ReaderCharge {
    fn drop(&mut self) {
        self.ledger
            .reader_memtables
            .fetch_sub(self.bytes, Ordering::AcqRel);
        // `meta` releases the metadata charge as it drops.
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    use super::*;

    thread_local! {
        static SEAM: RefCell<Option<Box<dyn FnOnce()>>> = const { RefCell::new(None) };
    }

    /// Runs `f` at the next [`seam`] this thread reaches, once.
    pub(super) fn at_seam(f: impl FnOnce() + 'static) {
        SEAM.with(|s| *s.borrow_mut() = Some(Box::new(f)));
    }

    pub(super) fn run_seam() {
        if let Some(f) = SEAM.with(|s| s.borrow_mut().take()) {
            f();
        }
    }

    thread_local! {
        static META_PEAK: Cell<u64> = const { Cell::new(0) };
    }

    /// Records the metadata share's live bytes after an addition.
    pub(super) fn note_metadata(live: u64) {
        META_PEAK.with(|p| p.set(p.get().max(live)));
    }

    pub(super) fn take_metadata_peak() -> u64 {
        META_PEAK.with(|p| p.replace(0))
    }

    fn ledger() -> Arc<Ledger> {
        Arc::new(Ledger::new(Limits {
            budget: 1 << 30,
            memtables: 1 << 20,
            block_cache: 0,
            background: 1 << 20,
            metadata: 1_000,
        }))
    }

    /// `try_grow` adds growth that fits the limit (less the bytes counted as
    /// pending) with no lock, refuses growth that does not and then changes
    /// nothing, and keeps the count exact.
    #[test]
    fn try_grow_fits_or_changes_nothing() {
        let l = ledger();
        let none = AtomicU64::new(0);
        let other = Charge::new(&l, Kind::Metadata, 600);
        let mut c = Charge::new(&l, Kind::Metadata, 0);
        assert!(c.try_grow(400, 1_000, &none));
        assert_eq!(l.live().2, 1_000);
        assert!(!c.try_grow(401, 1_000, &none), "1 B past the limit");
        assert_eq!(l.live().2, 1_000, "a refused growth changes nothing");
        assert!(
            c.try_grow(500, 1_000, &AtomicU64::new(100)),
            "pending bytes do not count"
        );
        assert_eq!(l.live().2, 1_100);
        assert!(c.try_grow(10, 1_000, &none), "shrinking always succeeds");
        assert_eq!(l.live().2, 610);
        drop(c);
        drop(other);
        assert_eq!(l.live().2, 0);
    }

    /// A held charge counted as pending (300 B of the 1,000 B live) is dropped
    /// while a lock-free growth reads the counts: its drop lowers `pending`,
    /// then the live count (`MetaCharge`'s drop order). If the growth read
    /// `pending` before the live count, it saw the freed bytes twice (in the
    /// stale `pending` and gone from live) and let 301 B in where only 300
    /// fit.
    #[test]
    fn try_grow_never_counts_freed_bytes_twice() {
        let l = ledger();
        let pending = Arc::new(AtomicU64::new(300));
        let _rest = Charge::new(&l, Kind::Metadata, 700);
        let held = Charge::new(&l, Kind::Metadata, 300);
        let p = Arc::clone(&pending);
        at_seam(move || {
            p.fetch_sub(300, Ordering::SeqCst);
            drop(held);
        });
        let mut c = Charge::new(&l, Kind::Metadata, 0);
        let grew = c.try_grow(301, 1_000, &pending);
        assert!(
            !grew,
            "a growth of 301 B fit a share holding 700 B of 1,000 (live {})",
            l.live().2
        );
        assert_eq!(l.live().2, 700);
    }

    /// A growth that needs eviction makes room under the cache lock while
    /// another thread's lock-free growth runs. If room were made first and the
    /// charge set after, the other growth could take that room, and the charge
    /// would then push the share past its limit while evictable bytes remain
    /// (`table_cache`: "`metadata.live` never passes the limit while something
    /// could be evicted").
    #[test]
    fn grow_locked_keeps_the_share_within_its_limit() {
        let l = ledger();
        let none = Arc::new(AtomicU64::new(0));
        // Three evictable tables of 200 B: 600 B live.
        let idle = RefCell::new(vec![
            Charge::new(&l, Kind::Metadata, 200),
            Charge::new(&l, Kind::Metadata, 200),
            Charge::new(&l, Kind::Metadata, 200),
        ]);
        // Another thread's charge, grown lock-free at the seam.
        let other = Rc::new(RefCell::new(Charge::new(&l, Kind::Metadata, 0)));
        let other_grew = Rc::new(Cell::new(false));
        let (o2, og, n2) = (Rc::clone(&other), Rc::clone(&other_grew), Arc::clone(&none));
        let mut c = Charge::new(&l, Kind::Metadata, 0);
        assert!(!c.try_grow(600, 1_000, &none), "fixture: 600 B do not fit");
        // Set after the fixture's own lock-free attempt, which reaches the
        // seam too: the other growth runs inside `grow_locked`.
        at_seam(move || og.set(o2.borrow_mut().try_grow(200, 1_000, &n2)));
        // `TableCache::make_room`'s loop, over the idle tables.
        let make_room = |extra: u64| {
            while l.live().2.saturating_add(extra) > 1_000 {
                if idle.borrow_mut().pop().is_none() {
                    return false;
                }
            }
            true
        };
        c.grow_locked(600, 1_000, &none, make_room);
        let left = idle.borrow().len();
        assert!(
            l.live().2 <= 1_000 || left == 0,
            "the share is {} B over its limit of 1,000 B with {left} evictable tables left \
             (the other growth took the room: {})",
            l.live().2 - 1_000,
            other_grew.get()
        );
        assert!(
            other_grew.get(),
            "the other growth ran at the seam and took the room made"
        );
        drop(other);
    }

    /// No one may observe the share over its limit while evictable tables
    /// remain, not even inside `grow_locked`. Charging first and evicting
    /// after would open such a window; a sampler at the seam sees it.
    #[test]
    fn grow_locked_never_shows_the_share_over_its_limit() {
        let l = ledger();
        let none = AtomicU64::new(0);
        // Three evictable tables of 200 B: 600 B live.
        let idle = Rc::new(RefCell::new(vec![
            Charge::new(&l, Kind::Metadata, 200),
            Charge::new(&l, Kind::Metadata, 200),
            Charge::new(&l, Kind::Metadata, 200),
        ]));
        let mut c = Charge::new(&l, Kind::Metadata, 0);
        assert!(!c.try_grow(600, 1_000, &none), "fixture: 600 B do not fit");
        // A sampler (`Db::memory_usage`) inside `grow_locked`.
        let seen = Rc::new(Cell::new(None));
        let (l2, i2, s2) = (Arc::clone(&l), Rc::clone(&idle), Rc::clone(&seen));
        at_seam(move || s2.set(Some((l2.live().2, i2.borrow().len()))));
        let make_room = |extra: u64| {
            while l.live().2.saturating_add(extra) > 1_000 {
                if idle.borrow_mut().pop().is_none() {
                    return false;
                }
            }
            true
        };
        c.grow_locked(600, 1_000, &none, make_room);
        let (live, left) = seen.get().expect("the sampler ran");
        assert!(
            live <= 1_000 || left == 0,
            "a sampler saw the share at {live} B, over its limit of 1,000 B, with {left} \
             evictable tables left"
        );
        assert!(l.live().2 <= 1_000, "the share ends within its limit");
    }

    /// At the default options, two parts of a merge of packed tables fit what
    /// a compaction may hold: five sources, and 300-byte values stored in a
    /// third.
    #[test]
    fn two_packed_parts_fit_the_default_budget() {
        let o = Options::default();
        let l = Limits::of(&o).unwrap();
        let room = reserve_terms(&o).1 + parts_loan(l.metadata);
        let encode = Some((true, usize::from(o.compression.threads)));
        let need = |parts, keys| parts_need(encode, parts, 5, 64, keys, Waits::Never);
        assert!(need(2, 750_000) <= room, "{} > {room}", need(2, 750_000));
        // Outputs of the most keys, which raw inputs may give, do not.
        assert!(need(2, output_key_limit(o.table_bytes)) > room);
        // While one part trains, the others may be at their most keys.
        let keys = 1_000_000;
        assert!(need(3, keys) - need(2, keys) >= keys * HASH_BYTES);
    }

    /// Parts that all train at once count a trainer and its samples each, and the first
    /// rows of each that are handed to its builder. Without dictionaries nothing changes.
    #[test]
    fn parts_that_never_wait_count_the_most_in_each() {
        use crate::compress as c;
        let need = |dict, parts, keys, waits| {
            // The same read-ahead for each number of parts.
            parts_need(Some((dict, 4)), parts, 5, parts, keys, waits)
        };
        // Few keys: the trainer is the most.
        let keys = 10_000;
        let trains = c::TRAINER_BYTES + c::PREFIX_BYTES as u64;
        let never = |parts| need(true, parts, keys, Waits::Never);
        let turns = |parts| need(true, parts, keys, Waits::Train);
        assert_eq!(never(1), turns(1));
        assert!(never(4) > 4 * trains && never(4) > turns(4));
        // Many: the hashes are, in every part of both.
        let keys = 1_000_000;
        assert_eq!(
            need(true, 4, keys, Waits::Never),
            need(true, 4, keys, Waits::Train)
        );
        assert_eq!(
            need(false, 4, keys, Waits::Never),
            need(false, 4, keys, Waits::Train)
        );
    }

    /// Rows that pack to 70 bytes give a million keys in an output. Two parts then
    /// fit if one at a time has the hashes of all of them.
    #[test]
    fn two_parts_of_a_million_keys_fit_the_default_budget_in_turns() {
        let o = Options::default();
        let l = Limits::of(&o).unwrap();
        let room = reserve_terms(&o).1 + parts_loan(l.metadata);
        let encode = Some((true, usize::from(o.compression.threads)));
        let keys = 1_050_000;
        let need = |free| parts_need(encode, 2, 5, 64, keys, Waits::Hashes(free));
        assert!(need(keys) > room);
        assert_eq!(need(keys), parts_need(encode, 2, 5, 64, keys, Waits::Never));
        let free = turn_keys(keys, 2);
        assert_eq!(free, keys * 2 / 5);
        assert!(need(free) <= room, "{} > {room}", need(free));
    }
}
