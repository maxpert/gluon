//! [`DbIter`], the public iterator, forward and in reverse.
//!
//! # What it holds
//!
//! - **One pin.** The version current at creation, by `Arc`, the
//!   `MemCell`s of its memtables, and the seq it reads at: the snapshot's, or
//!   `visible` loaded after the version, the order and argument of
//!   `Core::pin`. It is a long-lived pin: a compaction whose inputs it holds
//!   defers their deletion instead of waiting for it. So it may live across any
//!   writes, flushes and compactions, its own thread's included, in every
//!   `Background` mode.
//! - **No memtable.** When a memtable flushes, the flush puts its table in the
//!   cell, and the memtable is freed, whether the iterator is called again or
//!   not. The source over it goes on in the table at its next refill
//!   (`Source::follow`). For the table to hold what the iterator reads, the
//!   seq is registered for as long as it lives (`Snapshots::register_iter`).
//!   Only flushes look at it, so it costs compactions nothing: the files of
//!   the tables an iterator needs stay until it drops.
//! - **A merge over owned sources** ([`MergingIter`]): the memtable and
//!   the sealed memtables (each a cursor over its cell), each L0 table
//!   (loaded, owned), and each deeper level in its owned form
//!   ([`Over::level`]). The merge is built at the first positioning
//!   call, so `Db::iter` itself reads nothing and allocates nothing per
//!   source; later positioning calls re-seek it in place. Reads go through the
//!   block cache if the store has one, adaptive from one group, with no limit
//!   hint ([`Over`]).
//! - **Its buffers' charge**: the read-ahead, entry and cursor buffers of its
//!   sources and the merge's own state, a metadata charge whose growth makes
//!   room in the table cache (`MetaCharge`). The charge is recomputed after
//!   every positioning call and every direction switch (a switch re-seeks
//!   every source), after any `next` in which a source's buffer grew, after a
//!   `next` that leaves the iterator invalid, and every [`CHECK_EVERY`] `next`
//!   calls, which catches shrinking. The merge is a watched one
//!   (`MergingIter<'_, true>`): after each step it compares the stepped
//!   source's buffer bytes with the mark of the last charge and sets one flag,
//!   so a `next` reads one flag rather than walking the sources, and
//!   `Db::scan`'s unwatched merge carries no such check. The ledger is touched
//!   only when the bytes changed. Released on drop.
//! - **Its drop** ([`LongPin`], the last field, so it runs after the pin
//!   and the sources are gone) releases the charge, takes the seq out of the
//!   register and ends the long-lived pin, with no I/O. It holds the store's
//!   core by `Arc`: a destructor that borrowed the `Db` would make every
//!   holder's drop order matter to the borrow checker.
//!
//! # Resolution (forward)
//!
//! As `iter::scan_with`: an entry above the read seq is passed
//! (`advance`); a visible tombstone skips its user key in every source
//! (`skip_user_key`); a visible value stops the iterator there, and `key`
//! and `value` lend from the winning source; `next` is `skip_user_key`,
//! then resolution. Resolution stops, and the iterator becomes invalid, at
//! the first key at or above `upper_bound`. Nothing is copied per entry
//! beyond what the sources copy.
//!
//! # Resolution (reverse)
//!
//! The merge runs in reverse internal order (user key descending, seq
//! ascending), so a key's versions arrive oldest first, from every source
//! and from every key page of a version chain (`CONT_PREV`). The resolver
//! decides a key only once the merge has passed all its versions (as RocksDB's
//! `PrevInternal` does): it copies the key into the **saved entry** when it
//! reaches it, and, for each version at or below the read seq, the kind (and a
//! value's bytes) over the saved one, so the saved entry ends on the newest
//! visible version. A version above the read seq ends the key: every later one
//! is newer still, so the merge skips the key's remaining versions in every
//! source (`skip_user_key_back`). When the merge leaves the key, a saved value
//! makes the iterator valid there (`key` and `value` lend from the saved
//! entry) and a tombstone, or nothing visible, goes on to the next smaller
//! key. Resolution stops, and the iterator becomes invalid, at the first key
//! below `lower_bound`; a reverse seek at or past `upper_bound` starts below
//! it. `prev` is resolution from where the last one stopped (the merge already
//! stands on the next smaller key).
//!
//! **Direction switches** re-seek every source: `prev` after a forward
//! position saves the current key and seeks every source to its last entry
//! below it (`seek_rev_before`); `next` after a reverse one seeks every source
//! forward to the saved key and skips its versions. Either way the read size
//! restarts at one group. One seek per source per switch.
//!
//! The saved key's buffer is 1 KiB (the longest key) from the first
//! reverse call, and the value's grows to the largest visible value
//! passed; both are part of the charge, and neither allocates per entry once
//! grown.
//!
//! # Large values
//!
//! A value over 64 KiB that a table holds is not read as the iterator moves.
//! `value()` reads it, once for the position, into a buffer that lives until
//! the next move and has a charge of its own (made before the read); a walk
//! that never asks reads none of its bytes. In reverse the saved entry keeps
//! where the value is ([`LargeInput`], the table's file and the reference), not
//! its bytes. The file is there whenever `value()` comes: the pinned version
//! names every table a source reads, whatever a compaction replaced since, for
//! a snapshot's reads as for any other.
//!
//! # Errors
//!
//! A positioning call that fails returns its error and leaves the
//! iterator invalid; a later one starts afresh (it re-seeks every source,
//! or rebuilds the merge if it was never built). `next` on an invalid
//! iterator is `Ok`. A read error never poisons the store. `value()` cannot
//! return an error: it gives `None`, and the next call that moves the iterator
//! returns it.

use std::cell::{Cell, OnceCell};
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

use super::{Core, IterOptions, IterSeq, Snapshot, View, seam};
use crate::error::{Error, Result};
use crate::iter::{Form, Lazy, MergingIter, Over, PackedRef, Source, Val};
use crate::key::{Kind, MAX_KEY_LEN, Seq};
use crate::memtable::Place;
use crate::page::{Canary, LargeInput, planted};
use crate::range_del::{MemHeld, SpanCursor};
use crate::table_cache::{LoadedTable, MetaCharge};

/// `next` calls between two checks of the buffers' charge (see the module
/// docs).
const CHECK_EVERY: u32 = 64;

/// A bounded, snapshot-consistent iterator, forward and backward, over a
/// [`Db`]. `Send`, not `Sync`. Borrows the `Db`, so `close` cannot run while
/// it lives.
///
/// It starts unpositioned: call one of the `seek` methods first. A call that
/// returns an error leaves it invalid, and a later seek starts afresh.
///
/// [`Db`]: super::Db
pub struct DbIter<'db> {
    core: &'db Core,
    state: State<'db>,
    /// Declared after `state`: dropped after the pin and the sources.
    pin: LongPin,
    /// Not `Sync`: the iterator is one cursor, moved, not shared.
    _not_sync: PhantomData<Cell<()>>,
}

/// The long-lived pin's registration and the buffers' charge, ended on
/// drop (see "Its drop" in the module docs).
struct LongPin {
    core: Arc<Core>,
    /// The iterator's buffers, charged to the metadata share; released as
    /// the field drops.
    charge: MetaCharge,
    /// The iterator's seq, registered.
    seq: IterSeq,
}

impl Drop for LongPin {
    /// No I/O: a deferred deletion this pin held up is purged by the worker
    /// (`Threads`) or the next background step.
    fn drop(&mut self) {
        self.core.snapshots.release_iter(self.seq);
        self.core.unpin_long();
    }
}

/// An iterator's state for the values it reads on demand: packed and large
/// ones.
#[derive(Default)]
struct Codec {
    /// The saved packed value's table (`None`: one with no codec) and
    /// slot, and its decode.
    table: Option<Arc<LoadedTable>>,
    dict: u16,
    lazy: Lazy,
    /// The saved entry's large value, unread.
    saved_large: Option<LargeInput>,
    /// The large value `value()` read at this position, or `None` when that
    /// failed. Every call that moves the iterator empties it.
    large: OnceCell<Option<LargeRead>>,
    /// After RocksDB's iterator status: a value whose decode or read failed
    /// in `value()` (which then returned `None`), sticky until the next
    /// positioning call, which returns it and leaves the iterator invalid.
    fault: Cell<Option<Error>>,
}

/// A large value read, with its charge.
struct LargeRead {
    bytes: Vec<u8>,
    _charge: MetaCharge,
}

impl LargeRead {
    /// Charged before the buffer is made.
    fn new(core: &Core, v: &LargeInput) -> Result<LargeRead> {
        let mut charge = MetaCharge::new(&core.ledger, Some(&core.tables));
        charge.set(v.read_bytes() as u64);
        let mut bytes = Vec::new();
        v.read_into(&mut bytes)?;
        charge.set(bytes.capacity() as u64);
        Ok(LargeRead {
            bytes,
            _charge: charge,
        })
    }
}

struct State<'db> {
    view: Arc<View>,
    seq: Seq,
    lower: Option<Box<[u8]>>,
    upper: Option<Box<[u8]>>,
    /// Built at the first positioning call. Boxed: keeps `DbIter` small
    /// to move (one allocation, beside the merge's own, at the build).
    merge: Option<Box<MergingIter<'db, true>>>,
    /// Positioned on a visible pair: the merge's winner (forward), or the
    /// saved entry (reverse).
    valid: bool,
    /// `next` calls left until the next charge check.
    check_in: u32,
    /// Positioned by a reverse call. The merge then runs in reverse and stands
    /// at the first entry past the current key, and `key` and `value` lend
    /// from the saved entry (see "Resolution (reverse)" in the module docs).
    rev: bool,
    /// The saved entry's key: the user key being resolved in reverse, and
    /// once decided the current key. 1 KiB (`MAX_KEY_LEN`) from the first
    /// reverse call, so it never grows; empty until then.
    saved_key: Vec<u8>,
    /// The saved entry's value: the newest visible version's value seen so
    /// far, grown to the largest visible value passed.
    saved_value: Vec<u8>,
    /// What the saved value is: its bytes; a packed value's stored bytes,
    /// decoded on the first `value()` (its table, slot and decode in `codec`);
    /// or nothing, for a large one (`codec` says where it is).
    saved_form: Form,
    /// The saved buffers' capacities when last charged.
    saved_charged: usize,
    /// The on-demand state, made on first need (a packed or large value saved,
    /// a large one read, or a failure): boxed, so an iterator over raw values stays its size.
    codec: OnceCell<Box<Codec>>,
    /// `IterOptions::keys_only`: the sources decode no packed value and point
    /// to no large one.
    keys_only: bool,
    /// The span cursor, built with the merge when a range tombstone may exist;
    /// `None` otherwise. Boxed, as the merge.
    span: Option<Box<SpanCursor>>,
}

impl fmt::Debug for DbIter<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DbIter")
            .field("seq", &self.state.seq)
            .field("valid", &self.state.valid)
            .field("charged", &self.pin.charge.bytes())
            .finish_non_exhaustive()
    }
}

impl<'db> DbIter<'db> {
    /// `Db::iter`: refuses bad bounds and, at the cap, refuses at once and
    /// holds nothing; else takes the pin (see the module docs).
    pub(super) fn new(arc: &'db Arc<Core>, o: IterOptions<'_>) -> Result<DbIter<'db>> {
        let core: &'db Core = arc;
        if let (Some(lo), Some(hi)) = (o.lower_bound, o.upper_bound)
            && lo >= hi
        {
            return Err(Error::InvalidArgument(format!(
                "iterator lower bound ({} B) at or above its upper bound ({} B)",
                lo.len(),
                hi.len()
            )));
        }
        let (held, limit) = (core.reader_held(), core.ledger.limits.memtables);
        if held >= limit {
            return Err(Error::OverBudget(format!(
                "readers hold {held} B of flushed memtables, at or above the memtables share's \
                 limit {limit} B: try again once some of them are done"
            )));
        }
        // Registered before the version is loaded: a compaction that
        // waits for readers of an older version stops waiting. `pin` ends it;
        // nothing before that can fail.
        core.pin_long();
        // The version first, then the seq (`Core::pin`), registered as it is
        // loaded.
        let view = Arc::clone(&core.current.load().view);
        seam::seam(seam::Point::PinLoads);
        let at = o.snapshot.map(Snapshot::seq);
        let at = core.snapshots.register_iter(at, &core.visible);
        let pin = LongPin {
            core: Arc::clone(arc),
            charge: MetaCharge::new(&core.ledger, Some(&core.tables)),
            seq: at,
        };
        Ok(DbIter {
            core,
            state: State {
                view,
                seq: at.seq,
                lower: o.lower_bound.map(Box::from),
                upper: o.upper_bound.map(Box::from),
                merge: None,
                valid: false,
                check_in: CHECK_EVERY,
                rev: false,
                saved_key: Vec::new(),
                saved_value: Vec::new(),
                saved_form: Form::Raw,
                saved_charged: 0,
                codec: OnceCell::new(),
                keys_only: o.keys_only,
                span: None,
            },
            pin,
            _not_sync: PhantomData,
        })
    }

    /// Positions at the first live key `>= lower_bound` and `< upper_bound`.
    pub fn seek_to_first(&mut self) -> Result<()> {
        if let Some(e) = self.sticky() {
            return Err(e);
        }
        let r = self.position(None);
        // One user op per seek-family call.
        self.core.gate.op_done(1);
        r
    }

    /// The first live key `>= max(key, lower_bound)` and `< upper_bound`.
    pub fn seek(&mut self, key: &[u8]) -> Result<()> {
        if let Some(e) = self.sticky() {
            return Err(e);
        }
        let r = self.position(Some(key));
        self.core.gate.op_done(1);
        r
    }

    /// The next live key. On an unpositioned or exhausted iterator: Ok,
    /// still invalid.
    // A lending cursor, not an `Iterator`.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> Result<()> {
        if let Some(e) = self.sticky() {
            return Err(e);
        }
        let st = &mut self.state;
        if !st.valid {
            return Ok(());
        }
        if st.rev {
            return self.switch(State::turn_forward);
        }
        let r = st
            .merge
            .as_mut()
            .map_or(Ok(()), |m| m.skip_user_key())
            .and_then(|()| st.resolve());
        if r.is_err() {
            st.valid = false;
        }
        st.check_in -= 1;
        if st.check_in == 0
            || !st.valid
            || st.merge.as_ref().is_some_and(|m| m.grew())
            || st.span_changed()
        {
            self.update_charge();
        }
        r
    }

    /// Positions at the last live key `< upper_bound` and `>= lower_bound`
    /// (invalid if there is none).
    pub fn seek_to_last(&mut self) -> Result<()> {
        if let Some(e) = self.sticky() {
            return Err(e);
        }
        let r = self.position_rev(None);
        // One user op per seek-family call.
        self.core.gate.op_done(1);
        r
    }

    /// The last live key `<= key`, `< upper_bound` and `>= lower_bound`.
    pub fn seek_for_prev(&mut self, key: &[u8]) -> Result<()> {
        if let Some(e) = self.sticky() {
            return Err(e);
        }
        let r = self.position_rev(Some(key));
        self.core.gate.op_done(1);
        r
    }

    /// The previous live key. On an unpositioned or exhausted
    /// iterator: Ok, still invalid.
    pub fn prev(&mut self) -> Result<()> {
        if let Some(e) = self.sticky() {
            return Err(e);
        }
        let st = &mut self.state;
        if !st.valid {
            return Ok(());
        }
        if !st.rev {
            return self.switch(State::turn_back);
        }
        let r = st.resolve_rev();
        if r.is_err() {
            st.valid = false;
        }
        st.check_in -= 1;
        if st.check_in == 0
            || !st.valid
            || st.saved_bytes() != st.saved_charged
            || st.merge.as_ref().is_some_and(|m| m.grew())
            || st.span_changed()
        {
            self.update_charge();
        }
        r
    }

    /// Whether the iterator is positioned on a pair.
    pub fn valid(&self) -> bool {
        self.state.valid
    }

    /// The key the iterator is on; `None` when not valid. Lent until the next
    /// `&mut self` call.
    pub fn key(&self) -> Option<&[u8]> {
        self.state.key()
    }

    /// The value the iterator is on; `None` when not valid. Lent until the
    /// next `&mut self` call.
    ///
    /// A compressed value is decoded, and a value over 64 KiB read from its
    /// table, on the first call for the current entry (later calls lend the
    /// same bytes; the next move frees a large value's). If that fails this is
    /// `None` while [`DbIter::valid`] stays true, and the iterator records the
    /// error (`Corruption`, or `Io` for a read that failed), which the next
    /// `next`, `prev` or `seek*` returns, leaving the iterator invalid. A
    /// wrong byte is never lent. So a `None` at a valid position is an error
    /// to fetch with the next move, and a walk that never calls this does not
    /// notice a damaged large value.
    pub fn value(&self) -> Option<&[u8]> {
        self.state.value(self.core)
    }

    /// The start of every move: the large value read here is let go, and the
    /// sticky error, if any, taken (the iterator is then invalid).
    #[inline]
    fn sticky(&mut self) -> Option<Error> {
        self.state.codec.get_mut()?;
        self.take_sticky()
    }

    #[cold]
    #[inline(never)]
    fn take_sticky(&mut self) -> Option<Error> {
        let c = self.state.codec.get_mut()?;
        c.large.take();
        c.saved_large = None;
        let e = c.fault.get_mut().take()?;
        self.state.valid = false;
        Some(e)
    }

    /// A direction switch (`turn`: [`State::turn_back`] or
    /// [`State::turn_forward`]). It re-seeks every source, and a re-seek, as a
    /// positioning call, notes no growth step by step, so the charge is
    /// recomputed after it as after a positioning call. Out of line: the
    /// steady `next` and `prev` paths gain no work.
    #[cold]
    #[inline(never)]
    fn switch(&mut self, turn: fn(&mut State<'db>) -> Result<()>) -> Result<()> {
        let st = &mut self.state;
        let r = turn(st);
        if r.is_err() {
            st.valid = false;
        }
        self.update_charge();
        r
    }

    /// Seeks every source to `max(key, lower_bound)` (from the start if
    /// neither is set), building the merge if it is not built, then
    /// resolves. Any error leaves the iterator invalid.
    fn position(&mut self, key: Option<&[u8]>) -> Result<()> {
        let st = &mut self.state;
        st.valid = false;
        let r = st.seek(self.core, key);
        if r.is_err() {
            st.valid = false;
        }
        self.update_charge();
        r
    }

    /// Seeks every source in reverse to `key` (`None`: the end), clamped to
    /// the upper bound, building the merge if it is not built, then resolves
    /// in reverse. Any error leaves the iterator invalid.
    fn position_rev(&mut self, key: Option<&[u8]>) -> Result<()> {
        let st = &mut self.state;
        st.valid = false;
        let r = st.seek_rev(self.core, key);
        if r.is_err() {
            st.valid = false;
        }
        self.update_charge();
        r
    }

    /// Charges what the merge and its sources hold now, if it changed.
    fn update_charge(&mut self) {
        let st = &mut self.state;
        st.check_in = CHECK_EVERY;
        if let Some(m) = st.merge.as_mut() {
            m.take_grew();
        }
        st.saved_charged = st.saved_bytes();
        let bytes = st
            .merge
            .as_ref()
            .map_or(0, |m| {
                size_of::<MergingIter<'_, true>>().saturating_add(m.held_bytes())
            })
            .saturating_add(st.saved_charged) as u64;
        // The level lists the span cursor holds, which the table cache may
        // have let go.
        if let Some(sp) = st.span.as_mut() {
            sp.take_changed();
        }
        let bytes = bytes.saturating_add(st.span.as_ref().map_or(0, |sp| {
            (size_of::<SpanCursor>() as u64).saturating_add(sp.held_bytes())
        }));
        let pin = &mut self.pin;
        if bytes != pin.charge.bytes() {
            pin.charge.set(bytes);
        }
    }
}

impl<'db> State<'db> {
    /// The sources of the merge, newest first, unpositioned (decoding no packed
    /// value when `keys_only`). A memtable flushed since the iterator was made
    /// is its table by now, at the same place in the order.
    fn sources(&self, core: &'db Core) -> Result<Vec<Source<'db>>> {
        let over = Over {
            pages: core.cache.as_deref(),
            keys_only: self.keys_only,
        };
        let version = &self.view.version;
        let l0 = version.levels.first().map_or(&[][..], Vec::as_slice);
        let deeper = || (1..).zip(version.levels.iter().skip(1));
        let deeper = || deeper().filter(|(_, l)| !l.is_empty());
        let n = self.view.cells.len() + l0.len() + deeper().count();
        let mut out = Vec::with_capacity(n);
        for c in &self.view.cells {
            out.push(over.cell(c)?);
        }
        for t in l0 {
            out.push(over.table(t)?);
        }
        for (i, _) in deeper() {
            out.push(over.level(version, i));
        }
        Ok(out)
    }

    /// The span cursor over the same sources, which it owns, or `None` when
    /// they hold no range tombstone the iterator can meet (a memtable's flag is
    /// loaded after `seq` was, as in `SuperVersion::may_have_range_dels`). The
    /// list of a memtable flushed later stays with the cursor.
    fn span_cursor(&self) -> Result<Option<Box<SpanCursor>>> {
        let mut span = SpanCursor::new(self.seq);
        for c in &self.view.cells {
            let table = match &**c.place() {
                Place::Mem(m) => {
                    if m.has_range_dels()
                        && let Some(f) = m.range_dels()
                    {
                        span.mem(MemHeld::Owned(f));
                    }
                    None
                }
                Place::Table(t) => Some(Arc::clone(t)),
            };
            if let Some(list) = table.map(|t| t.range_dels()).transpose()?.flatten() {
                span.table(list);
            }
        }
        if self.view.version.has_range_dels() {
            super::span_version(&mut span, &self.view.version)?;
        }
        Ok((!span.is_empty()).then(|| Box::new(span)))
    }

    fn seek(&mut self, core: &'db Core, key: Option<&[u8]>) -> Result<()> {
        self.rev = false;
        let target = match (key, self.lower.as_deref()) {
            (Some(k), Some(lo)) => Some(if k < lo { lo } else { k }),
            (k, lo) => k.or(lo),
        };
        // At or past the upper bound already: nothing to read.
        if let (Some(t), Some(up)) = (target, self.upper.as_deref())
            && t >= up
            && !planted(Canary::IterUpperInclusive)
        {
            return Ok(());
        }
        match self.merge.as_mut() {
            Some(m) => m.seek(target)?,
            None => {
                self.span = self.span_cursor()?;
                let sources = self.sources(core)?;
                self.merge = Some(Box::new(MergingIter::new(sources, target)?.watched()));
            }
        }
        self.resolve()
    }

    /// Whether the span cursor's held lists changed since the last charge.
    #[inline]
    fn span_changed(&mut self) -> bool {
        self.span.as_mut().is_some_and(|sp| sp.take_changed())
    }

    /// From the merge's current entry, steps to the first visible value
    /// below the upper bound (see "Resolution" in the module docs).
    fn resolve(&mut self) -> Result<()> {
        self.valid = false;
        let Some(m) = self.merge.as_mut() else {
            return Ok(());
        };
        loop {
            let Some(w) = m.current() else {
                return Ok(());
            };
            let s = m.source(w);
            if let Some(up) = self.upper.as_deref() {
                let key = s.key();
                let past = if planted(Canary::IterUpperInclusive) {
                    key > up
                } else {
                    key >= up
                };
                if past {
                    return Ok(());
                }
            }
            if s.seq() > self.seq && !planted(Canary::IterIgnoresSnapshot) {
                m.advance()?;
                continue;
            }
            // The newest visible version, covered by a newer range tombstone:
            // the key is dead.
            if let Some(sp) = self.span.as_mut()
                && sp.seq_at(s.key())?.0 > s.seq()
            {
                m.skip_user_key()?;
                continue;
            }
            match s.kind() {
                Kind::Value => {
                    self.valid = true;
                    return Ok(());
                }
                Kind::Tombstone if planted(Canary::IterTombstoneAdvances) => m.advance()?,
                Kind::Tombstone => m.skip_user_key()?,
            }
        }
    }

    fn key(&self) -> Option<&[u8]> {
        if !self.valid {
            return None;
        }
        if self.rev {
            return Some(&self.saved_key);
        }
        let m = self.merge.as_ref()?;
        Some(m.source(m.current()?).key())
    }

    fn value(&self, core: &Core) -> Option<&[u8]> {
        if !self.valid {
            return None;
        }
        let r = if self.rev {
            match self.saved_form {
                Form::Raw => return Some(&self.saved_value),
                Form::Packed => self.saved_decoded(),
                Form::Large => self.large(core, || {
                    self.codec()
                        .saved_large
                        .clone()
                        .ok_or_else(|| Error::InvalidArgument("no large value saved".into()))
                }),
            }
        } else {
            let m = self.merge.as_ref()?;
            match m.source(m.current()?).value() {
                Ok(Val::Bytes(v)) => Ok(v),
                Ok(Val::Large(at)) => self.large(core, || at.input()),
                Err(e) => Err(e),
            }
        };
        match r {
            Ok(v) => Some(v),
            Err(e) => self.failed(e),
        }
    }

    /// The saved packed value, decoded on the first call.
    #[cold]
    #[inline(never)]
    fn saved_decoded(&self) -> Result<&[u8]> {
        let c = self.codec();
        c.lazy
            .get(|out| crate::iter::unpack(c.table.as_deref(), c.dict, &self.saved_value, out))
    }

    /// The current entry's large value, read on the first call from where
    /// `at` says it is.
    #[cold]
    #[inline(never)]
    fn large(&self, core: &Core, at: impl FnOnce() -> Result<LargeInput>) -> Result<&[u8]> {
        let cell = &self.codec().large;
        let mut failed = None;
        let read = cell.get_or_init(|| {
            at().and_then(|v| LargeRead::new(core, &v))
                .map_err(|e| failed = Some(e))
                .ok()
        });
        match read {
            Some(r) => Ok(&r.bytes),
            // Asked again after a failure: the first error is already kept.
            None => {
                Err(failed.unwrap_or_else(|| Error::corruption("a large value whose read failed")))
            }
        }
    }

    /// A value whose decode or read failed: the error kept (sticky, the first one),
    /// and no bytes lent.
    #[cold]
    #[inline(never)]
    fn failed(&self, e: Error) -> Option<&[u8]> {
        let fault = &self.codec().fault;
        let first = fault.take().unwrap_or(e);
        fault.set(Some(first));
        None
    }

    /// The codec state, made now if it is not.
    #[cold]
    fn codec(&self) -> &Codec {
        self.codec.get_or_init(Box::default)
    }

    /// Bytes the saved entry's buffers hold.
    #[inline]
    fn saved_bytes(&self) -> usize {
        self.saved_key.capacity()
            + self.saved_value.capacity()
            + self.codec.get().map_or(0, |c| c.lazy.room)
    }

    /// The saved key's buffer at its full size (1 KiB), on the first
    /// reverse call: it never grows after.
    fn saved_ready(&mut self) {
        if self.saved_key.capacity() < MAX_KEY_LEN {
            self.saved_key.reserve(MAX_KEY_LEN - self.saved_key.len());
        }
    }

    /// A reverse seek (see "Resolution (reverse)" in the module docs): `key`
    /// below the lower bound finds nothing and reads nothing; `key` at or
    /// above the upper bound (or `None` with an upper bound) lands before the
    /// upper bound; else on the last entry `<= key`.
    fn seek_rev(&mut self, core: &'db Core, key: Option<&[u8]>) -> Result<()> {
        self.rev = true;
        self.saved_ready();
        if let (Some(k), Some(lo)) = (key, self.lower.as_deref())
            && k < lo
        {
            return Ok(());
        }
        if self.merge.is_none() {
            self.span = self.span_cursor()?;
            let sources = self.sources(core)?;
            self.merge = Some(Box::new(MergingIter::unpositioned(sources).watched()));
        }
        let Some(m) = self.merge.as_mut() else {
            return Ok(());
        };
        match (key, self.upper.as_deref()) {
            (Some(k), Some(up)) if k >= up => m.seek_rev_before(up)?,
            (None, Some(up)) => m.seek_rev_before(up)?,
            (k, _) => m.seek_rev(k)?,
        }
        self.resolve_rev()
    }

    /// `prev` on a forward iterator. The current key is saved, every source is
    /// re-seeked to its last entry below it (`seek_rev_before`; the read size
    /// restarts at one group), and resolution runs in reverse.
    fn turn_back(&mut self) -> Result<()> {
        self.saved_ready();
        let Some(m) = self.merge.as_mut() else {
            return Ok(());
        };
        let Some(w) = m.current() else {
            return Ok(());
        };
        self.saved_key.clear();
        self.saved_key.extend_from_slice(m.source(w).key());
        self.rev = true;
        m.restart_read_ahead();
        if planted(Canary::RevSwitchNoSkip) {
            m.seek_rev(Some(&self.saved_key))?;
        } else {
            m.seek_rev_before(&self.saved_key)?;
        }
        self.resolve_rev()
    }

    /// `next` on a reverse iterator. Every source is re-seeked to the current
    /// (saved) key, forward, the merge skips that key's versions, and
    /// resolution runs forward.
    fn turn_forward(&mut self) -> Result<()> {
        let Some(m) = self.merge.as_mut() else {
            return Ok(());
        };
        self.rev = false;
        m.restart_read_ahead();
        m.seek(Some(&self.saved_key))?;
        if !planted(Canary::RevSwitchNoSkip)
            && let Some(w) = m.current()
            && m.source(w).key() == self.saved_key.as_slice()
        {
            m.skip_user_key()?;
        }
        self.resolve()
    }

    /// From the merge's current entry, in reverse, decides user keys until one
    /// is a visible value at or above the lower bound (see "Resolution
    /// (reverse)" in the module docs).
    fn resolve_rev(&mut self) -> Result<()> {
        self.valid = false;
        let Some(m) = self.merge.as_mut() else {
            return Ok(());
        };
        loop {
            let Some(mut w) = m.current() else {
                return Ok(());
            };
            let key = m.source(w).key();
            if self.lower.as_deref().is_some_and(|lo| key < lo) {
                return Ok(());
            }
            self.saved_key.clear();
            self.saved_key.extend_from_slice(key);
            // The kind of the newest visible version passed so far, and
            // its sequence (compared with the cover).
            let mut newest: Option<Kind> = None;
            let mut newest_seq: Seq = 0;
            loop {
                let s = m.source(w);
                if s.seq() > self.seq {
                    // Every later version of the key, in any source, is
                    // newer still.
                    m.skip_user_key_back()?;
                    break;
                }
                if newest.is_none() || !planted(Canary::RevKeepsOldest) {
                    let kind = s.kind();
                    if kind == Kind::Value {
                        // A packed version is copied as stored, not decoded,
                        // and of a large one only its place is kept: only the
                        // one the key resolves to is read, on `value()`.
                        match s.packed() {
                            Some(p) => {
                                if self.codec.get().is_none() {
                                    let _ = self.codec.set(Box::default());
                                }
                                if let Some(c) = self.codec.get_mut() {
                                    save_packed(&mut self.saved_value, &mut c.table, p);
                                    c.dict = p.dict;
                                    self.saved_form = Form::Packed;
                                }
                            }
                            None => {
                                self.saved_value.clear();
                                match s.value()? {
                                    Val::Bytes(v) => {
                                        self.saved_form = Form::Raw;
                                        self.saved_value.extend_from_slice(v);
                                    }
                                    Val::Large(at) => {
                                        save_large(&mut self.codec, at.input()?);
                                        self.saved_form = Form::Large;
                                    }
                                }
                            }
                        }
                    }
                    newest = Some(kind);
                    newest_seq = s.seq();
                }
                m.prev()?;
                match m.current() {
                    Some(n) if m.source(n).key() == self.saved_key.as_slice() => w = n,
                    _ => break,
                }
            }
            if newest == Some(Kind::Value) {
                // Unless a newer range tombstone covers it.
                let covered = match self.span.as_mut() {
                    Some(sp) => sp.seq_at(&self.saved_key)?.0 > newest_seq,
                    None => false,
                };
                if !covered {
                    if self.saved_form == Form::Packed
                        && let Some(c) = self.codec.get_mut()
                    {
                        // The decoded buffer grown now, so the charge
                        // after this call covers it.
                        c.lazy.reset(&self.saved_value);
                    }
                    self.valid = true;
                    return Ok(());
                }
            }
        }
    }
}

/// Keeps where visible version `v`, a large value, is.
#[cold]
#[inline(never)]
fn save_large(codec: &mut OnceCell<Box<Codec>>, v: LargeInput) {
    if codec.get().is_none() {
        let _ = codec.set(Box::default());
    }
    if let Some(c) = codec.get_mut() {
        c.saved_large = Some(v);
    }
}

/// Copies visible version `p` (a packed value, not decoded) over the saved
/// value: its stored bytes, and its table (one `Arc` clone when the table
/// changes).
#[cold]
#[inline(never)]
fn save_packed(value: &mut Vec<u8>, table: &mut Option<Arc<LoadedTable>>, p: PackedRef<'_>) {
    value.clear();
    value.extend_from_slice(p.stored);
    let same = match (&*table, p.table) {
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        (None, None) => true,
        _ => false,
    };
    if !same {
        *table = p.table.cloned();
    }
}
