//! The packed table writer behind [`super::Output`], shared by flush and
//! compaction.
//!
//! An output with compression on hands every entry to a [`Packer`], which
//! decides per value and adds it to the table builder, in entry order:
//!
//! 1. **Prefix, dictionary mode only.** The output's first entries are
//!    buffered whole until they hold [`compress::PREFIX_BYTES`] (keys, values
//!    and a 16 B header per entry, [`HDR`]), then up to
//!    [`compress::HELD_OUT_BYTES`] more: the held-out entries. The buffer is
//!    bounded by the sum: an entry that would pass it ends the buffer before
//!    it. No group is written before the decision. A large value a compaction
//!    leaves in its input, or a flush in its memtable, counts whole, though
//!    only its reference is buffered ([`Prefix::larges`]).
//! 2. **Decision.** The samples are the prefix's candidates (`Value`
//!    entries above `min_value_bytes` raw and at most 65,536 B), whole, in
//!    order, the first [`compress::MAX_TRAIN_SAMPLES`] of them. Under 256 KiB of them, or with no held-out candidate (a table
//!    that ends inside the prefix: the keep rule has no evidence,
//!    `KeepScore::keep` with `held_out_raw` 0), the table gets no dictionary
//!    (slot 0). Otherwise `compress::train`, then the keep rule
//!    (`compress::score_dictionary` on the held-out candidates, capped at 256
//!    KiB; the saving scaled to the table's expected candidate bytes,
//!    [`expected_candidates`]).
//! 3. **The gate, per value, in entry order.** A batch is the candidates of
//!    one group (key page); batch `k` is in skip mode when fewer than 1 in 16
//!    of batch `k − 2`'s attempts packed (batches 0 and 1 never): it tries
//!    only its candidates `0, 8, 16, ..`. A tried candidate is packed
//!    (`ValueEncoder::pack`: the 12.5% rule and verify-after-encode) or stored
//!    raw. A value that closes the open group is decided again under the new
//!    group, where it is candidate 0 and always tried; if that packs, the open
//!    group is closed before it (`Table2Builder::close_group`), so a value is
//!    always decided under the batch of the group that holds it.
//! 4. **Placement** by the stored length: the builder's (`add_packed`:
//!    kind 2 at or under the cutoff, kind 5 above; a raw value as `add`).
//!
//! With encode workers ([`compress::EncodePool`]) the entries go to them ahead
//! of the builder in encode batches ([`compress::EncodeBatch`], 64 KiB of keys
//! and values; not the gate's batches). One is filled, handed over whole,
//! encoded, and comes back with its results, from which its entries are
//! committed without a copy; then it is filled again. A job has at most
//! [`compress::window_batches`] of them (`threads × ENCODE_WINDOW_BYTES` of
//! entries), and with all in use it waits for the oldest. The gate takes the results in entry order, and a result the
//! skip rule says was not tried is dropped. So the bytes do not depend on the
//! thread count: threads change only the work wasted in skip mode. When the
//! window must be emptied (a cut, the table's end), the batch being filled is
//! encoded on the job thread, while the workers finish the ones before it.
//! An entry too large for a batch (a value above 65,536 B, never encoded) is
//! not queued: the window is drained and the entry committed from the caller's
//! bytes, in the same order.
//!
//! **A failure** (a worker that panicked, a write error) can lose the rest of a
//! batch, so a packer that returned an error takes nothing more and does not
//! finish. A packer dropped with batches out takes back the queued ones and
//! waits for those being encoded, so that its charge ends after its memory.
//!
//! **The cut:** [`Packer::reaches`] answers the compaction's size rule on
//! stored bytes: `Σ key + stored + 16` over the entries committed. While the
//! window holds entries their raw size bounds them from above; only when that
//! bound reaches the cut is the window drained and the exact size compared, so
//! the cut points are those of an encode on the job thread. While the prefix
//! is buffered nothing is stored yet: the buffered entries count raw until
//! that reaches the cut, and from then on each candidate counts its stored
//! length without a dictionary (an estimate; exact when the table then ends
//! inside the prefix, since such a table gets slot 0).
//!
//! What a packer holds (the prefix buffer, the window, its encoder, the
//! dictionary) is charged to the background share; `budget::encode_term`
//! bounds it.

use std::borrow::Cow;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, mpsc};

use crate::budget::{self, Charge, Ledger};
use crate::compress::{
    self, EncodeBatch, EncodeDone, EncodePool, EncodeTask, MAX_RAW_LEN, TableEncDict, ValueEncoder,
};
use crate::error::{Error, Result};
use crate::key::{Kind, Seq};
use crate::page::LargeSource;
use crate::table2::{FileSink, Table2Builder};

use super::ENTRY_OVERHEAD;

/// The prefix buffer's header per entry: `original` (u64), the value's
/// length (u32), the key's (u16), the kind (u8) and whether the stored
/// seq is 0 (u8). So an entry takes `16 + key + value` bytes of the
/// buffer, the per-entry estimate of a compaction's cut.
const HDR: usize = compress::PREFIX_ENTRY_OVERHEAD;
const _: () = assert!(HDR == 16 && ENTRY_OVERHEAD as usize == HDR);

/// The prefix buffer's bound: the prefix and the held-out entries.
const CAP: usize = compress::PREFIX_BUFFER_BYTES as usize;

/// The smallest capacity the prefix buffer grows to.
const ARENA_MIN: usize = 64 << 10;

/// How a table writer encodes: given to an [`super::Output`] whose codec is
/// simdlz.
#[derive(Debug, Clone)]
pub(crate) struct Encode {
    /// `WriteMode::Dictionaries`: a prefix and a per-table dictionary;
    /// otherwise (`NoDictionary`) every table is slot 0.
    pub dictionaries: bool,
    /// `compression.min_value_bytes`.
    pub min_value_bytes: usize,
    /// The table's expected size, for the keep rule's scaling, in its unit:
    /// `Stored(table_bytes)` for a compaction (which cuts on stored bytes),
    /// `Raw(memtable_bytes)` for a flush ([`keep_rule_t`]).
    pub target: TargetSize,
    /// The store's encode workers; `None`: encode on the job's thread.
    pub pool: Option<Arc<EncodePool>>,
}

/// One entry, borrowed.
#[derive(Clone, Copy)]
struct Ent<'a> {
    key: &'a [u8],
    seq: Seq,
    original: Seq,
    kind: Kind,
    value: &'a [u8],
}

impl Ent<'_> {
    /// The cut's raw estimate of the entry (and its bytes in the buffer).
    fn raw_size(&self) -> u64 {
        (HDR + self.key.len() + self.value.len()) as u64
    }
}

/// A gate candidate: a `Value` above `min` raw and at most 65,536 B.
#[inline]
fn is_candidate(kind: Kind, len: usize, min: usize) -> bool {
    kind == Kind::Value && len > min && len <= MAX_RAW_LEN
}

/// Appends `e` to the prefix buffer.
fn put_entry(arena: &mut Vec<u8>, e: &Ent<'_>) {
    // Stored seqs are the original or 0 (a zeroed version).
    let zeroed = e.seq != e.original && e.seq == 0;
    debug_assert!(
        e.seq == e.original || zeroed,
        "a stored seq is its original or 0"
    );
    arena.extend_from_slice(&e.original.to_le_bytes());
    arena.extend_from_slice(&(e.value.len() as u32).to_le_bytes());
    arena.extend_from_slice(&(e.key.len() as u16).to_le_bytes());
    arena.push(e.kind as u8);
    arena.push(u8::from(zeroed));
    arena.extend_from_slice(e.key);
    arena.extend_from_slice(e.value);
}

/// The entry at `at` of a prefix buffer [`put_entry`] wrote, and where the
/// next one starts. `Err` on a buffer it did not write (a bug).
fn read_entry(arena: &[u8], at: usize) -> Result<(Ent<'_>, usize)> {
    let bad = || Error::corruption("packer: a damaged prefix buffer");
    let h = arena.get(at..at + HDR).ok_or_else(bad)?;
    let original = u64::from_le_bytes(h[0..8].try_into().map_err(|_| bad())?);
    let vlen = u32::from_le_bytes(h[8..12].try_into().map_err(|_| bad())?) as usize;
    let klen = usize::from(u16::from_le_bytes(h[12..14].try_into().map_err(|_| bad())?));
    let kind = Kind::from_u8(h[14]).ok_or_else(bad)?;
    let seq = if h[15] == 1 { 0 } else { original };
    let k0 = at + HDR;
    let key = arena.get(k0..k0 + klen).ok_or_else(bad)?;
    let value = arena.get(k0 + klen..k0 + klen + vlen).ok_or_else(bad)?;
    Ok((
        Ent {
            key,
            seq,
            original,
            kind,
            value,
        },
        k0 + klen + vlen,
    ))
}

/// Every entry of a prefix buffer, in order.
fn entries(arena: &[u8]) -> impl Iterator<Item = Result<(usize, Ent<'_>)>> + '_ {
    let mut at = 0usize;
    std::iter::from_fn(move || {
        if at >= arena.len() {
            return None;
        }
        Some(read_entry(arena, at).map(|(e, next)| {
            let start = at;
            at = next;
            (start, e)
        }))
    })
}

/// The buffered entries' candidate bytes `cand` when the table ended inside
/// the buffer; otherwise scaled from the buffered bytes `buffered` to the
/// table's expected size `target` (never below `cand`).
fn expected_candidates(cand: u64, buffered: u64, target: u64, ended: bool) -> u64 {
    if ended || buffered == 0 || target <= buffered {
        return cand;
    }
    let t = u128::from(cand) * u128::from(target) / u128::from(buffered);
    u64::try_from(t).unwrap_or(u64::MAX).max(cand)
}

/// The unit a table's expected size is given in. A compaction cuts its output
/// on stored bytes, so `table_bytes` is [`TargetSize::Stored`]; a flush writes
/// a memtable, whose size (`memtable_bytes`) counts raw bytes:
/// [`TargetSize::Raw`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TargetSize {
    Raw(u64),
    Stored(u64),
}

/// The keep rule's `T`, in raw candidate bytes, from the buffered entries'
/// candidate bytes `cand`, their raw size `buffered_raw` and their stored size
/// `buffered_stored` (both as the cut counts them: `16 + key + value`, the
/// value stored without a dictionary for `buffered_stored`), and the table's
/// expected size `target`. The buffered size is taken in `target`'s unit, so a
/// stored target is not scaled by raw bytes. `cand` when the table ended
/// inside the buffer, when the buffered size in `target`'s unit is 0, and
/// never below `cand`.
pub(crate) fn keep_rule_t(
    cand: u64,
    buffered_raw: u64,
    buffered_stored: u64,
    target: TargetSize,
    ended: bool,
) -> u64 {
    let (buffered, target) = match target {
        TargetSize::Raw(t) => (buffered_raw, t),
        TargetSize::Stored(t) => (buffered_stored, t),
    };
    expected_candidates(cand, buffered, target, ended)
}

/// The last of `samples` that fit [`compress::HELD_OUT_BYTES`]
/// together, moved out (in order) as the held-out candidates, and their bytes.
fn hold_out_tail<'a>(samples: &mut Vec<&'a [u8]>) -> (Vec<&'a [u8]>, u64) {
    let mut bytes = 0usize;
    let mut from = samples.len();
    while from > 0 && bytes + samples[from - 1].len() <= compress::HELD_OUT_BYTES {
        from -= 1;
        bytes += samples[from].len();
    }
    (samples.split_off(from), bytes as u64)
}

/// The buffered entries' stored size, `16 + key + value` each with
/// a candidate's value stored without a dictionary, when the cut has not
/// measured it ([`Prefix::est`]): their raw size `raw` with the candidates'
/// `cand` bytes scaled by the held-out candidates' stored-without-a-dictionary
/// ratio (`score`), so no second encode of the buffer runs. An estimate, like
/// the cut's.
fn stored_estimate(raw: u64, cand: u64, score: &compress::KeepScore) -> u64 {
    if score.held_out_raw == 0 {
        return raw;
    }
    let scaled =
        u128::from(cand) * u128::from(score.stored_without) / u128::from(score.held_out_raw);
    let scaled = u64::try_from(scaled).unwrap_or(u64::MAX);
    raw.saturating_sub(cand).saturating_add(scaled)
}

/// The cut's estimate of one entry while the prefix is buffered: its
/// stored length without a dictionary for a candidate that packs, else
/// its raw length.
fn estimate(enc: &mut Option<ValueEncoder>, min: usize, e: &Ent<'_>) -> Result<u64> {
    let len = if is_candidate(e.kind, e.value.len(), min) {
        compress::encode_one(enc, e.value, None, min)?.map_or(e.value.len(), |s| s.len())
    } else {
        e.value.len()
    };
    Ok((HDR + e.key.len() + len) as u64)
}

/// A large value left where it is ([`LargeSource`]) among the buffered
/// entries. Never a candidate, so only [`Packer::decide`]'s feed needs it.
struct BufferedLarge {
    /// Its place: before the arena's entry at this offset.
    at: usize,
    key: Vec<u8>,
    seq: Seq,
    original: Seq,
    value: LargeSource,
}

/// The prefix buffer.
struct Prefix {
    /// Entries as [`put_entry`] writes them; at most [`CAP`] bytes.
    arena: Vec<u8>,
    /// The large values left where they are, in entry order.
    larges: Vec<BufferedLarge>,
    /// `16 + key + value` of each of `larges`: what they would take of the
    /// arena. Every decision counts it ([`Prefix::raw`]), so a table's bytes
    /// do not depend on where its large values are.
    larges_raw: usize,
    /// Where the prefix ends (the held-out entries start), once it holds
    /// [`compress::PREFIX_BYTES`].
    prefix_end: Option<usize>,
    /// The cut's estimate of the buffered entries, once their raw size
    /// reached a cut ([`estimate`]).
    est: Option<u64>,
}

impl Prefix {
    /// The buffered entries' raw size, `16 + key + value` each.
    fn raw(&self) -> usize {
        self.arena.len() + self.larges_raw
    }

    /// Marks where the prefix ends once it holds enough.
    fn mark_end(&mut self) {
        if self.prefix_end.is_none() && self.raw() >= compress::PREFIX_BYTES {
            self.prefix_end = Some(self.arena.len());
        }
    }

    /// Bytes held, by capacity.
    fn held(&self) -> usize {
        self.arena.capacity()
            + self.larges.capacity() * size_of::<BufferedLarge>()
            + self
                .larges
                .iter()
                .map(|l| l.key.capacity() + l.value.held())
                .sum::<usize>()
    }
}

/// The skip rule's state, per group of the table.
#[derive(Debug, Default)]
struct Gate {
    /// The ordinal of the open group the counters are for.
    group: u64,
    /// (attempts, passes) of the batches of groups `group − 2` and
    /// `group − 1`.
    back2: (u64, u64),
    back1: (u64, u64),
    /// The open group's batch: attempts, passes, candidates.
    att: u64,
    pass: u64,
    cands: u64,
}

impl Gate {
    /// Moves to group `g` (at or after the current one).
    fn roll_to(&mut self, g: u64) {
        while self.group < g {
            self.back2 = self.back1;
            self.back1 = (self.att, self.pass);
            self.att = 0;
            self.pass = 0;
            self.cands = 0;
            self.group += 1;
        }
    }

    /// Whether the open group's batch is in skip mode: fewer than 1 in 16
    /// of batch `group − 2`'s attempts passed (batches 0 and 1 never).
    fn skip(&self) -> bool {
        let (a, p) = self.back2;
        self.group >= 2 && a > 0 && 16 * p < a
    }

    /// Whether the next candidate of the open group's batch is tried.
    fn tries_next(&self) -> bool {
        !self.skip() || self.cands.is_multiple_of(8)
    }

    /// Counts one candidate of the open group: `tried`, and if so whether
    /// it packed.
    fn count(&mut self, tried: bool, packed: bool) {
        self.cands += 1;
        self.att += u64::from(tried);
        self.pass += u64::from(tried && packed);
    }
}

/// The encode-ahead window: batches of consecutive entries.
struct Window {
    pool: Arc<EncodePool>,
    /// This window's tasks in the pool.
    job: u64,
    tx: mpsc::Sender<EncodeDone>,
    rx: mpsc::Receiver<EncodeDone>,
    /// The batches handed over, in entry order; `None` until encoded.
    sent: VecDeque<Option<EncodeBatch>>,
    /// The ticket of `sent[0]`; tickets number the batches handed over.
    head: u64,
    /// The batch being filled, never empty.
    open: Option<EncodeBatch>,
    /// Committed batches, to be filled again.
    spare: Vec<EncodeBatch>,
    /// The batches made, wherever they are now.
    made: usize,
    /// The most batches at once.
    cap: usize,
    /// The cut's raw estimate of the entries held.
    est: u64,
    /// The most the batches held (for a test).
    #[cfg(test)]
    peak: usize,
}

impl Window {
    fn new(pool: Arc<EncodePool>) -> Window {
        let (tx, rx) = mpsc::channel();
        let cap = compress::window_batches(pool.threads());
        Window {
            job: pool.job(),
            pool,
            tx,
            rx,
            sent: VecDeque::new(),
            head: 0,
            open: None,
            spare: Vec::new(),
            made: 0,
            cap,
            est: 0,
            #[cfg(test)]
            peak: 0,
        }
    }

    fn is_empty(&self) -> bool {
        self.sent.is_empty() && self.open.is_none()
    }

    /// Bytes held: every batch at its fixed size, wherever it is.
    fn held(&self) -> usize {
        self.made * EncodeBatch::HELD
            + self.sent.capacity() * size_of::<Option<EncodeBatch>>()
            + self.spare.capacity() * size_of::<EncodeBatch>()
    }

    /// The oldest batch handed over, once it is encoded; `None` when none is
    /// out.
    fn next_encoded(&mut self) -> Result<Option<EncodeBatch>> {
        loop {
            let Some(head) = self.sent.front_mut() else {
                return Ok(None);
            };
            if let Some(batch) = head.take() {
                self.sent.pop_front();
                self.head += 1;
                return Ok(Some(batch));
            }
            let d = self.rx.recv().map_err(|_| {
                Error::InvalidArgument("packer: the encode workers are gone".into())
            })?;
            d.result?;
            let slot = d
                .ticket
                .checked_sub(self.head)
                .and_then(|i| usize::try_from(i).ok())
                .and_then(|i| self.sent.get_mut(i));
            let Some(slot) = slot else {
                return Err(Error::InvalidArgument(
                    "packer: an encode result for no queued batch".into(),
                ));
            };
            *slot = Some(d.batch);
        }
    }

    /// Frees the spare batches of an empty window.
    fn release(&mut self) {
        debug_assert!(self.is_empty());
        self.spare = Vec::new();
        self.sent = VecDeque::new();
        self.made = 0;
    }
}

impl Drop for Window {
    /// Waits until no worker has a batch of this window: the queued ones are
    /// taken back, the ones being encoded come back in a moment.
    fn drop(&mut self) {
        self.pool.withdraw(self.job);
        // With this sender gone only the tasks being encoded have one, and each
        // drops its own whatever happens to it: the wait ends.
        self.tx = mpsc::channel().0;
        while self.rx.recv().is_ok() {}
    }
}

/// What the packers of a split merge's parts share, so that together they hold
/// little more than one does.
#[derive(Debug)]
pub(crate) struct Shared {
    /// Held while a dictionary is trained: one trainer at a time.
    train: Mutex<()>,
    /// The parts, which share one window's batches.
    parts: usize,
}

impl Shared {
    pub(crate) fn new(parts: usize) -> Arc<Shared> {
        Arc::new(Shared {
            train: Mutex::new(()),
            parts: parts.max(1),
        })
    }
}

/// The packed writer of one output (module docs).
pub(crate) struct Packer {
    cfg: Encode,
    prefix: Option<Prefix>,
    /// The table's dictionary, once kept (slot 1).
    dict: Option<Arc<TableEncDict>>,
    /// The job thread's encoder, made on first use.
    enc: Option<ValueEncoder>,
    gate: Gate,
    /// Before `charge`: dropped first, so its memory is gone when the charge
    /// is.
    window: Option<Window>,
    shared: Option<Arc<Shared>>,
    /// The cut's size of the entries committed to the builder: `Σ key +
    /// stored + 16`.
    committed: u64,
    /// The prefix buffer's capacity while [`Packer::decide`] feeds its
    /// entries (taken out of `prefix`, still alive): charged until it is
    /// dropped.
    feeding: usize,
    /// An error was returned: entries may be missing from the table.
    failed: bool,
    charge: Charge,
}

impl std::fmt::Debug for Packer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Packer")
            .field("cfg", &self.cfg)
            .field("buffering", &self.prefix.is_some())
            .field("dict", &self.dict.as_ref().map(|d| d.id()))
            .field("committed", &self.committed)
            .finish_non_exhaustive()
    }
}

impl Packer {
    pub(crate) fn new(cfg: Encode, ledger: &Arc<Ledger>) -> Packer {
        let prefix = cfg.dictionaries.then(|| Prefix {
            arena: Vec::new(),
            larges: Vec::new(),
            larges_raw: 0,
            prefix_end: None,
            est: None,
        });
        let window = cfg.pool.as_ref().map(|p| Window::new(Arc::clone(p)));
        Packer {
            cfg,
            prefix,
            dict: None,
            enc: None,
            gate: Gate::default(),
            window,
            shared: None,
            committed: 0,
            feeding: 0,
            failed: false,
            charge: Charge::new(ledger, budget::Kind::Background, 0),
        }
    }

    /// This packer writes for one part of a split merge. Before the first
    /// entry. Changes no byte of the table.
    pub(crate) fn share(&mut self, shared: Arc<Shared>) {
        if let Some(w) = self.window.as_mut() {
            w.cap = (w.cap / shared.parts).max(1);
        }
        self.shared = Some(shared);
    }

    /// The bytes the packer holds, by capacity where it has one.
    fn held(&self) -> u64 {
        let prefix = self.prefix.as_ref().map_or(0, Prefix::held) + self.feeding;
        let window = self.window.as_ref().map_or(0, Window::held);
        let enc = self.enc.as_ref().map_or(0, ValueEncoder::memory_bytes);
        let dict = if self.dict.is_some() {
            compress::ENC_DICT_BYTES as usize
        } else {
            0
        };
        (prefix + window + enc + dict) as u64
    }

    fn recharge(&mut self) {
        let h = self.held();
        self.charge.set(h);
    }

    /// Runs one step of the packer; after a step that failed, no other runs.
    fn step<T>(&mut self, f: impl FnOnce(&mut Packer) -> Result<T>) -> Result<T> {
        if self.failed {
            return Err(Error::InvalidArgument("packer: used after an error".into()));
        }
        let r = f(self);
        self.failed = r.is_err();
        r
    }

    /// Takes one entry, in internal order (`seq` is the stored seq: the
    /// original or 0).
    pub(crate) fn push(
        &mut self,
        b: &mut Table2Builder<FileSink>,
        key: &[u8],
        seq: Seq,
        original: Seq,
        kind: Kind,
        value: &[u8],
    ) -> Result<()> {
        let e = Ent {
            key,
            seq,
            original,
            kind,
            value,
        };
        self.step(|p| p.take(b, e))
    }

    fn take(&mut self, b: &mut Table2Builder<FileSink>, e: Ent<'_>) -> Result<()> {
        if let Some(p) = self.prefix.as_mut() {
            let m = HDR + e.key.len() + e.value.len();
            if p.raw() + m <= CAP {
                let need = p.arena.len() + m;
                if need > p.arena.capacity() {
                    // `need <= raw + m <= CAP` and `ARENA_MIN < CAP`.
                    let want = need
                        .max(p.arena.capacity().saturating_mul(2))
                        .clamp(ARENA_MIN, CAP);
                    p.arena.reserve_exact(want - p.arena.len());
                }
                put_entry(&mut p.arena, &e);
                p.mark_end();
                if p.est.is_some() {
                    let add = estimate(&mut self.enc, self.cfg.min_value_bytes, &e)?;
                    if let Some(x) = self.prefix.as_mut().and_then(|p| p.est.as_mut()) {
                        *x += add;
                    }
                }
                self.recharge();
                return Ok(());
            }
            // The entry would pass the buffer: decide with what it holds.
            self.decide(b, false)?;
        }
        self.feed(b, e)
    }

    /// [`Packer::push`] of a large value left in a compaction's input or a
    /// flush's memtable: the same decisions, from its length alone.
    pub(crate) fn push_large(
        &mut self,
        b: &mut Table2Builder<FileSink>,
        key: &[u8],
        seq: Seq,
        original: Seq,
        value: &LargeSource,
    ) -> Result<()> {
        self.step(|p| p.take_large(b, key, seq, original, value))
    }

    fn take_large(
        &mut self,
        b: &mut Table2Builder<FileSink>,
        key: &[u8],
        seq: Seq,
        original: Seq,
        value: &LargeSource,
    ) -> Result<()> {
        if let Some(p) = self.prefix.as_mut() {
            let m = HDR + key.len() + value.len();
            if p.raw() + m <= CAP {
                p.larges.push(BufferedLarge {
                    at: p.arena.len(),
                    key: key.to_vec(),
                    seq,
                    original,
                    value: value.clone(),
                });
                p.larges_raw += m;
                p.mark_end();
                if let Some(x) = p.est.as_mut() {
                    *x += m as u64;
                }
                self.recharge();
                return Ok(());
            }
            self.decide(b, false)?;
        }
        self.feed_large(b, key, seq, original, value)
    }

    /// [`Packer::feed`] of a large value left where it is: the entries in
    /// the window are committed first, then it.
    fn feed_large(
        &mut self,
        b: &mut Table2Builder<FileSink>,
        key: &[u8],
        seq: Seq,
        original: Seq,
        value: &LargeSource,
    ) -> Result<()> {
        self.drain(b)?;
        b.add_large_original(key, seq, original, value)?;
        self.committed += (HDR + key.len() + value.len()) as u64;
        Ok(())
    }

    /// The compaction's size rule on stored bytes: whether the output's size
    /// plus `pending` (the section bytes) reaches `table_bytes`. Exact on the
    /// entries committed; the window is drained only when its raw bound
    /// reaches the cut.
    pub(crate) fn reaches(
        &mut self,
        b: &mut Table2Builder<FileSink>,
        table_bytes: u64,
        pending: u64,
    ) -> Result<bool> {
        self.step(|p| p.size_reaches(b, table_bytes, pending))
    }

    fn size_reaches(
        &mut self,
        b: &mut Table2Builder<FileSink>,
        table_bytes: u64,
        pending: u64,
    ) -> Result<bool> {
        let reach = |x: u64| x.saturating_add(pending) >= table_bytes;
        if let Some(p) = self.prefix.as_mut() {
            if !reach(p.raw() as u64) {
                return Ok(false);
            }
            if p.est.is_none() {
                let mut est = p.larges_raw as u64;
                for r in entries(&p.arena) {
                    let (_, e) = r?;
                    est += estimate(&mut self.enc, self.cfg.min_value_bytes, &e)?;
                }
                p.est = Some(est);
            }
            let est = p.est.unwrap_or(u64::MAX);
            self.recharge();
            return Ok(reach(est));
        }
        let bound = self
            .committed
            .saturating_add(self.window.as_ref().map_or(0, |w| w.est));
        if !reach(bound) {
            return Ok(false);
        }
        self.drain(b)?;
        Ok(reach(self.committed))
    }

    /// Ends the table: the decision if the prefix is still buffered, then
    /// every entry committed. The builder may then finish.
    pub(crate) fn finish(&mut self, b: &mut Table2Builder<FileSink>) -> Result<()> {
        self.step(|p| p.end(b))
    }

    fn end(&mut self, b: &mut Table2Builder<FileSink>) -> Result<()> {
        if self.prefix.is_some() {
            self.decide(b, true)?;
        }
        self.drain(b)?;
        self.enc = None;
        if let Some(w) = self.window.as_mut() {
            w.release();
        }
        self.recharge();
        Ok(())
    }

    /// The dictionary decision over the buffered entries, then the entries, in
    /// order. `ended`: the table ends with them.
    fn decide(&mut self, b: &mut Table2Builder<FileSink>, ended: bool) -> Result<()> {
        let Some(p) = self.prefix.take() else {
            return Ok(());
        };
        // Out of `prefix`, the buffer is still held until `drop(p)`.
        self.feeding = p.held();
        let min = self.cfg.min_value_bytes;
        let end = p.prefix_end.unwrap_or(p.arena.len());
        // Counted first, so that each list is allocated once, at its size.
        let (mut sample_bytes, mut cand) = (0u64, 0u64);
        let (mut n_samples, mut n_held) = (0usize, 0usize);
        for r in entries(&p.arena) {
            let (at, e) = r?;
            if !is_candidate(e.kind, e.value.len(), min) {
                continue;
            }
            cand += e.value.len() as u64;
            if at < end {
                sample_bytes += e.value.len() as u64;
                n_samples += 1;
            } else {
                n_held += 1;
            }
        }
        // Buffering cut short by an entry that would pass the
        // buffer (a large value near the 4 MiB mark) leaves no held-out entry,
        // yet the table goes on: the keep rule's evidence is then the buffered
        // candidates' last ones, at most `HELD_OUT_BYTES`, and the rest are
        // the samples. So the list then holds every candidate at first; the
        // trainer, whose term it is in, does not run yet.
        let tail = n_held == 0 && !ended;
        if !tail {
            n_samples = n_samples.min(compress::MAX_TRAIN_SAMPLES);
        }
        let mut samples: Vec<&[u8]> = Vec::with_capacity(n_samples);
        let mut held: Vec<&[u8]> = Vec::with_capacity(n_held);
        for r in entries(&p.arena) {
            let (at, e) = r?;
            if !is_candidate(e.kind, e.value.len(), min) {
                continue;
            }
            if at >= end {
                held.push(e.value);
            } else if samples.len() < n_samples {
                samples.push(e.value);
            }
        }
        if tail {
            let moved;
            (held, moved) = hold_out_tail(&mut samples);
            sample_bytes -= moved;
            samples.truncate(compress::MAX_TRAIN_SAMPLES);
            samples.shrink_to_fit();
        }
        // Under 256 KiB of samples `train` keeps nothing; with no held-out
        // candidate the keep rule has no evidence and keeps nothing either
        // (`KeepScore::keep`), so neither trains.
        let dict = if sample_bytes >= compress::MIN_TRAIN_BYTES as u64 && !held.is_empty() {
            // A training error keeps no dictionary: the table is slot 0.
            let trained = {
                let one = self.shared.as_ref().map(|s| s.train.lock());
                let trained = compress::train(&samples, min);
                drop(one);
                trained
            };
            match trained {
                Ok(Some(d)) => {
                    if self.enc.is_none() {
                        self.enc = Some(ValueEncoder::new()?);
                    }
                    let keep = match self.enc.as_mut() {
                        Some(enc) => {
                            let score = compress::score_dictionary(enc, &d, &held, min);
                            let raw = p.raw() as u64;
                            let stored =
                                p.est.unwrap_or_else(|| stored_estimate(raw, cand, &score));
                            let t = keep_rule_t(cand, raw, stored, self.cfg.target, ended);
                            score.keep(d.as_bytes().len(), t)
                        }
                        None => false,
                    };
                    keep.then_some(d)
                }
                Ok(None) | Err(_) => None,
            }
        } else {
            None
        };
        drop(samples);
        drop(held);
        if let Some(d) = dict {
            b.set_dictionary(d.as_bytes())?;
            self.dict = Some(Arc::new(d));
        }
        self.recharge();
        let mut larges = p.larges.iter().peekable();
        for r in entries(&p.arena) {
            let (at, e) = r?;
            while let Some(l) = larges.next_if(|l| l.at <= at) {
                self.feed_large(b, &l.key, l.seq, l.original, &l.value)?;
            }
            self.feed(b, e)?;
        }
        for l in larges {
            self.feed_large(b, &l.key, l.seq, l.original, &l.value)?;
        }
        drop(p);
        self.feeding = 0;
        self.recharge();
        Ok(())
    }

    /// An entry after the decision: committed now, or queued in the
    /// window behind the entries before it.
    fn feed(&mut self, b: &mut Table2Builder<FileSink>, e: Ent<'_>) -> Result<()> {
        let candidate = is_candidate(e.kind, e.value.len(), self.cfg.min_value_bytes);
        let queue = match self.window.as_ref() {
            Some(w) => candidate || !w.is_empty(),
            None => false,
        };
        if !queue {
            return self.commit(b, e, None);
        }
        let n = e.key.len() + e.value.len();
        if n > EncodeBatch::MAX_ENTRY || !candidate && e.value.len() > MAX_RAW_LEN {
            // Too large for a batch: a value above 64 KiB (up to
            // `LARGE_VALUE_MAX`, never encoded). The entries before it are
            // committed first, then it, from the caller's bytes. The same order
            // as on the job thread, so the same bytes.
            self.drain(b)?;
            return self.commit(b, e, None);
        }
        let full = |w: &Window| w.open.as_ref().is_some_and(|o| !o.takes(n));
        if self.window.as_ref().is_some_and(full) {
            self.send_open(b)?;
        }
        let Some(w) = self.window.as_mut() else {
            return self.commit(b, e, None);
        };
        let made = w.made;
        let open = w.open.get_or_insert_with(|| {
            w.spare.pop().unwrap_or_else(|| {
                w.made += 1;
                EncodeBatch::new()
            })
        });
        open.push(e.key, e.seq, e.original, e.kind, e.value, candidate);
        w.est += e.raw_size();
        if w.made > made {
            self.recharge();
        }
        Ok(())
    }

    /// Hands the batch being filled to the workers. With every batch of the
    /// window in use, commits the oldest, so that one is free again.
    fn send_open(&mut self, b: &mut Table2Builder<FileSink>) -> Result<()> {
        let min = self.cfg.min_value_bytes;
        if let Some(w) = self.window.as_mut()
            && let Some(batch) = w.open.take()
        {
            let task = EncodeTask {
                job: w.job,
                ticket: w.head + w.sent.len() as u64,
                batch,
                dict: self.dict.clone(),
                min_value_bytes: min,
                reply: w.tx.clone(),
            };
            let encoded = match w.pool.submit(task) {
                Ok(()) => None,
                Err(EncodeTask {
                    mut batch, dict, ..
                }) => {
                    // The pool is shut down: encode here.
                    batch.encode(&mut self.enc, dict.as_deref(), min)?;
                    Some(batch)
                }
            };
            w.sent.push_back(encoded);
        }
        while self.window.as_ref().is_some_and(|w| w.sent.len() >= w.cap) {
            self.commit_oldest(b)?;
        }
        self.recharge();
        Ok(())
    }

    /// Commits the oldest batch handed over, once it is encoded. `false` when
    /// there is none.
    fn commit_oldest(&mut self, b: &mut Table2Builder<FileSink>) -> Result<bool> {
        let Some(w) = self.window.as_mut() else {
            return Ok(false);
        };
        match w.next_encoded()? {
            Some(batch) => self.commit_batch(b, batch).map(|()| true),
            None => Ok(false),
        }
    }

    /// Commits the entries of an encoded batch, which is then spare.
    fn commit_batch(
        &mut self,
        b: &mut Table2Builder<FileSink>,
        mut batch: EncodeBatch,
    ) -> Result<()> {
        let mut raw = 0;
        for q in batch.entries() {
            let e = Ent {
                key: q.key,
                seq: q.item.seq,
                original: q.item.original,
                kind: q.item.kind,
                value: q.value,
            };
            raw += e.raw_size();
            self.commit(b, e, q.item.candidate.then_some(q.stored))?;
        }
        batch.clear();
        if let Some(w) = self.window.as_mut() {
            w.est -= raw;
            #[cfg(test)]
            {
                w.peak = w.peak.max(w.made * batch.held());
            }
            w.spare.push(batch);
        }
        Ok(())
    }

    /// Commits every entry of the window. The batch being filled is encoded
    /// here first: the workers have the ones before it, and the job would only
    /// wait.
    fn drain(&mut self, b: &mut Table2Builder<FileSink>) -> Result<()> {
        let mut last = self.window.as_mut().and_then(|w| w.open.take());
        if let Some(batch) = last.as_mut() {
            batch.encode(
                &mut self.enc,
                self.dict.as_deref(),
                self.cfg.min_value_bytes,
            )?;
            self.recharge();
        }
        while self.commit_oldest(b)? {}
        if let Some(batch) = last {
            self.commit_batch(b, batch)?;
        }
        self.recharge();
        Ok(())
    }

    /// The candidate's encode: `ready` from its batch, else made here.
    fn encoded<'a>(
        &mut self,
        value: &[u8],
        ready: Option<Option<&'a [u8]>>,
    ) -> Result<Option<Cow<'a, [u8]>>> {
        if let Some(r) = ready {
            return Ok(r.map(Cow::Borrowed));
        }
        let made = self.enc.is_none();
        let r = compress::encode_one(
            &mut self.enc,
            value,
            self.dict.as_deref(),
            self.cfg.min_value_bytes,
        );
        // The job's encoder is charged from when it is made (an
        // entry committed with no window recharges nothing else).
        if made && self.enc.is_some() {
            self.recharge();
        }
        Ok(r?.map(Cow::Owned))
    }

    /// Adds `e` to the builder under the gate, in entry order. `ready`: its
    /// encode, if it has been made (`Some(None)`: it stays raw).
    fn commit(
        &mut self,
        b: &mut Table2Builder<FileSink>,
        e: Ent<'_>,
        ready: Option<Option<&[u8]>>,
    ) -> Result<()> {
        let size = |len: usize| (HDR + e.key.len() + len) as u64;
        if !is_candidate(e.kind, e.value.len(), self.cfg.min_value_bytes) {
            b.add_original(e.key, e.seq, e.original, e.kind, e.value)?;
            self.committed += size(e.value.len());
            return Ok(());
        }
        self.gate.roll_to(b.open_group());
        if self.gate.tries_next() {
            let stored = self.encoded(e.value, ready)?;
            let len = match &stored {
                Some(s) => {
                    b.add_packed_original(e.key, e.seq, e.original, s)?;
                    s.len()
                }
                None => {
                    b.add_original(e.key, e.seq, e.original, e.kind, e.value)?;
                    e.value.len()
                }
            };
            // A value that closed the group is candidate 0 of the new
            // one, tried there too: the same encode.
            self.gate.roll_to(b.open_group());
            self.gate.count(true, stored.is_some());
            self.committed += size(len);
            return Ok(());
        }
        // Not tried in this batch (skip mode). Stored raw, it would close
        // the open group: decided again under the new group, where it is
        // candidate 0 and tried.
        if b.would_close(e.key, e.seq, e.value.len(), false) {
            let stored = self.encoded(e.value, ready)?;
            let len = match &stored {
                Some(s) => {
                    b.close_group(e.key, e.seq)?;
                    b.add_packed_original(e.key, e.seq, e.original, s)?;
                    s.len()
                }
                None => {
                    b.add_original(e.key, e.seq, e.original, e.kind, e.value)?;
                    e.value.len()
                }
            };
            self.gate.roll_to(b.open_group());
            self.gate.count(true, stored.is_some());
            self.committed += size(len);
            return Ok(());
        }
        b.add_original(e.key, e.seq, e.original, e.kind, e.value)?;
        self.gate.count(false, false);
        self.committed += size(e.value.len());
        Ok(())
    }
}

#[cfg(test)]
mod window_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// A prefix cut short keeps its last candidates, up to
    /// `HELD_OUT_BYTES`, as the held-out ones.
    #[test]
    fn a_cut_short_prefix_holds_out_its_tail() {
        let a = vec![1u8; 60_000];
        let b = vec![2u8; 40_000];
        let mut samples: Vec<&[u8]> = (0..80)
            .map(|i| if i % 2 == 0 { &a[..] } else { &b[..] })
            .collect();
        let n = samples.len();
        let (held, moved) = hold_out_tail(&mut samples);
        assert!(!held.is_empty() && moved <= compress::HELD_OUT_BYTES as u64);
        assert_eq!(moved, held.iter().map(|v| v.len() as u64).sum::<u64>());
        assert_eq!(
            samples.len() + held.len(),
            n,
            "every candidate kept, in one list"
        );
        let next = samples.last().map_or(0, |v| v.len()) as u64;
        assert!(
            moved + next > compress::HELD_OUT_BYTES as u64,
            "as many as fit"
        );
        let mut empty: Vec<&[u8]> = Vec::new();
        assert_eq!(hold_out_tail(&mut empty), (Vec::new(), 0));
    }

    /// The stored estimate scales the candidates by the held-out
    /// ratio and keeps the rest raw.
    #[test]
    fn the_stored_estimate_scales_only_the_candidates() {
        let score = compress::KeepScore {
            held_out_raw: 1_000,
            stored_without: 250,
            stored_with: 100,
        };
        assert_eq!(stored_estimate(10_000, 8_000, &score), 2_000 + 2_000);
        let none = compress::KeepScore::default();
        assert_eq!(stored_estimate(10_000, 8_000, &none), 10_000);
    }

    #[test]
    fn prefix_entries_round_trip() {
        let mut a = Vec::new();
        let es = [
            Ent {
                key: b"k1",
                seq: 7,
                original: 7,
                kind: Kind::Value,
                value: b"v1",
            },
            Ent {
                key: b"",
                seq: 0,
                original: 9,
                kind: Kind::Tombstone,
                value: b"",
            },
            Ent {
                key: &[0xFF; 1024],
                seq: 0,
                original: 0,
                kind: Kind::Value,
                value: &[3; 70_000],
            },
        ];
        for e in &es {
            put_entry(&mut a, e);
        }
        assert_eq!(
            a.len() as u64,
            es.iter().map(Ent::raw_size).sum::<u64>(),
            "an entry takes 16 + key + value bytes"
        );
        let got: Vec<_> = entries(&a).map(|r| r.unwrap().1).collect();
        assert_eq!(got.len(), 3);
        for (g, e) in got.iter().zip(&es) {
            assert_eq!(
                (g.key, g.seq, g.original, g.kind, g.value),
                (e.key, e.seq, e.original, e.kind, e.value)
            );
        }
        assert!(read_entry(&a[..a.len() - 1], 0).is_ok());
        assert!(
            entries(&a[..a.len() - 1]).any(|r| r.is_err()),
            "a short buffer is an error"
        );
    }

    #[test]
    fn the_gate_follows_the_batch_two_back() {
        let mut g = Gate::default();
        // Batch 0: 16 attempts, none packed; batch 1: one packed.
        for _ in 0..16 {
            assert!(g.tries_next());
            g.count(true, false);
        }
        g.roll_to(1);
        assert!(!g.skip(), "batch 1 never skips");
        g.count(true, true);
        g.roll_to(2);
        assert!(g.skip(), "batch 2: batch 0 passed 0 of 16");
        assert!(g.tries_next(), "candidate 0 is always tried");
        g.count(true, true);
        for i in 1..9 {
            assert_eq!(g.tries_next(), i % 8 == 0, "candidate {i}");
            g.count(g.tries_next(), false);
        }
        g.roll_to(3);
        assert!(!g.skip(), "batch 3: batch 1 passed 1 of 1");
        g.roll_to(4);
        assert!(!g.skip(), "batch 4: batch 2 passed 1 of its 2 attempts");
    }

    /// Compressible words, deterministic.
    fn words(seed: &mut u64, n: usize) -> Vec<u8> {
        const W: [&[u8]; 8] = [
            b"alpha ",
            b"beta ",
            b"gamma ",
            b"delta ",
            b"storage ",
            b"engine ",
            b"value ",
            b"key ",
        ];
        let mut v = Vec::with_capacity(n + 16);
        while v.len() < n {
            *seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            v.extend_from_slice(W[(*seed >> 61) as usize]);
        }
        v.truncate(n);
        v
    }

    /// 200 values of 1-2 KiB, one of `big` bytes, 100 more small ones.
    fn big_after_small(big: usize) -> Vec<(Vec<u8>, Vec<u8>)> {
        let mut s = 0xCE_F1u64;
        let mut out = Vec::new();
        for i in 0..301u64 {
            let n = if i == 200 {
                big
            } else {
                1_024 + (i as usize * 37) % 1_024
            };
            out.push((format!("k{i:06}").into_bytes(), words(&mut s, n)));
        }
        out
    }

    /// What one packed table run measured.
    struct Run {
        bytes: Vec<u8>,
        /// The most the window held at once (`Window::peak`).
        window_peak: usize,
        /// The most the packer charged at once.
        charged_peak: u64,
    }

    /// Writes `entries` through a packer (`threads` encode workers; 0: on
    /// this thread) into one table on a `SimFs`.
    fn write_table(dictionaries: bool, threads: usize, entries: &[(Vec<u8>, Vec<u8>)]) -> Run {
        use crate::fs::{Fs, SimFs};
        use crate::page::ObjectIdentity;
        use crate::table2::Table2Options;
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        let dir = std::path::Path::new("/t");
        fs.create_dir_all(dir).unwrap();
        let path = dir.join("1.gtb");
        let sink = FileSink::create(&fs, &path).unwrap();
        let id = ObjectIdentity {
            store_uuid: [7; 16],
            origin_shard: 0,
            object_id: 1,
            nonce: 9,
        };
        let mut b = Table2Builder::new(sink, Table2Options::default(), id).unwrap();
        let o = crate::Options::legacy_runs();
        let ledger = Arc::new(Ledger::new(budget::Limits::of(&o).unwrap()));
        let pool = (threads > 0).then(|| Arc::new(EncodePool::start(threads).unwrap()));
        let cfg = Encode {
            dictionaries,
            min_value_bytes: o.compression.min_value_bytes as usize,
            target: TargetSize::Stored(64 << 20),
            pool,
        };
        let mut p = Packer::new(cfg, &ledger);
        for (i, (k, v)) in entries.iter().enumerate() {
            let seq = i as u64 + 1;
            p.push(&mut b, k, seq, seq, Kind::Value, v).unwrap();
        }
        p.finish(&mut b).unwrap();
        let window_peak = p.window.as_ref().map_or(0, |w| w.peak);
        let charged_peak = ledger.background_peak();
        drop(p);
        b.finish().unwrap();
        Run {
            bytes: fs.read_all(&path).unwrap(),
            window_peak,
            charged_peak,
        }
    }

    /// A non-candidate value above 65,536 B fed while the window holds entries
    /// is not copied into the window (the window stays inside its term), and
    /// the bytes are those of the job thread. Both routes: `feed` (no
    /// dictionary) and `decide` (the value is in the prefix).
    #[test]
    fn a_large_value_behind_the_window_is_not_copied_into_it() {
        let big = 3 << 20;
        let entries = big_after_small(big);
        for dictionaries in [false, true] {
            let inline = write_table(dictionaries, 0, &entries);
            let threads = 2;
            let run = write_table(dictionaries, threads, &entries);
            assert!(
                run.bytes == inline.bytes,
                "dictionaries {dictionaries}: the bytes of the job thread"
            );
            let term = threads as u64 * compress::ENCODE_WINDOW_TERM;
            assert!(
                run.window_peak > 0 && (run.window_peak as u64) < term,
                "dictionaries {dictionaries}: the window held {} B at most, its term is {term} B",
                run.window_peak
            );
            assert!(
                run.window_peak < big,
                "dictionaries {dictionaries}: the large value was copied into the window"
            );
            let _ = run.charged_peak;
        }
    }

    /// While `decide` feeds the buffered entries, the prefix buffer is still
    /// charged (until it is dropped).
    #[test]
    fn the_prefix_buffer_stays_charged_while_it_is_fed() {
        let entries = big_after_small(3 << 20);
        let arena: usize = entries.iter().map(|(k, v)| HDR + k.len() + v.len()).sum();
        // The buffer grows to its bound: 3 MiB in one step, then doubling
        // past it is clamped to `CAP`.
        assert!(
            arena > CAP / 2 && arena <= CAP,
            "fixture: {arena} B buffered"
        );
        let run = write_table(true, 0, &entries);
        let enc = ValueEncoder::new().unwrap().memory_bytes() as u64;
        // Feeding the entries makes the job's encoder while the buffer
        // (`CAP` of capacity) is still alive: both are charged at once.
        assert!(
            run.charged_peak >= CAP as u64 + enc,
            "peak charge {} B under the buffer {CAP} B and the encoder {enc} B",
            run.charged_peak
        );
    }

    /// A stored target is scaled by the buffered entries' stored size, a raw
    /// target by their raw size. At a ratio of 1/3 the stored scaling gives
    /// three times what scaling a stored target by raw bytes would, which is
    /// an underestimate.
    #[test]
    fn keep_rule_t_scales_a_stored_target_by_stored_bytes() {
        // 4 MB buffered raw, of which 3 MB candidates at about 1/3: 1 MB
        // stored for them, 1 MB of other entries raw.
        let (cand, raw, stored) = (3_000_000u64, 4_000_000u64, 2_000_000u64);
        let t = keep_rule_t(cand, raw, stored, TargetSize::Stored(64_000_000), false);
        assert_eq!(
            t, 96_000_000,
            "T = cand × table_bytes / buffered stored = 3 MB × 64 MB / 2 MB"
        );
        let t = keep_rule_t(cand, raw, stored, TargetSize::Raw(64_000_000), false);
        assert_eq!(
            t, 48_000_000,
            "a raw target (a flush's memtable): T = cand × target / buffered raw"
        );
        // Ratio 1/3 on every buffered byte: three times the raw scaling.
        let t_stored = keep_rule_t(cand, cand, cand / 3, TargetSize::Stored(64_000_000), false);
        let t_raw_scaled = expected_candidates(cand, cand, 64_000_000, false);
        assert_eq!(
            t_stored,
            3 * t_raw_scaled,
            "ratio 1/3: the stored scaling is 3× the raw one"
        );
    }

    /// The edges of `T`.
    #[test]
    fn keep_rule_t_edges() {
        // Ended inside the buffer: the buffered candidates.
        assert_eq!(
            keep_rule_t(100, 1_000, 400, TargetSize::Stored(10_000), true),
            100
        );
        assert_eq!(
            keep_rule_t(100, 1_000, 400, TargetSize::Raw(10_000), true),
            100
        );
        // Never below `cand` (a target at or under the buffered size).
        assert_eq!(
            keep_rule_t(100, 1_000, 400, TargetSize::Stored(300), false),
            100
        );
        assert_eq!(
            keep_rule_t(100, 1_000, 400, TargetSize::Raw(500), false),
            100
        );
        // A buffered size of 0 in the target's unit: `cand`, no division.
        assert_eq!(
            keep_rule_t(0, 1_000, 0, TargetSize::Stored(10_000), false),
            0
        );
        assert_eq!(keep_rule_t(0, 0, 0, TargetSize::Raw(10_000), false), 0);
        // Saturates, never panics.
        assert_eq!(
            keep_rule_t(u64::MAX, u64::MAX, 1, TargetSize::Stored(u64::MAX), false),
            u64::MAX
        );
        // The stored unit with a stored size above the raw (incompressible
        // candidates and their varints): still `cand × target / stored`.
        assert_eq!(
            keep_rule_t(1_000, 1_000, 2_000, TargetSize::Stored(20_000), false),
            10_000
        );
    }

    #[test]
    fn expected_candidates_scale_up_only() {
        assert_eq!(expected_candidates(100, 1_000, 10_000, false), 1_000);
        assert_eq!(expected_candidates(100, 1_000, 10_000, true), 100);
        assert_eq!(expected_candidates(100, 1_000, 500, false), 100);
        assert_eq!(expected_candidates(100, 0, 500, false), 100);
    }
}
