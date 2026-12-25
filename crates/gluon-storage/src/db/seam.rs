//! The publish point of the engine and the seams around it.
//!
//! [`Published`] is a type of its own, in a module of its own, so that no
//! other code can reach the atomic with another ordering: a `Relaxed` there
//! would be wrong and no test would reliably catch it.
//!
//! A [`seam`] is a point where a unit test runs a step of another thread by
//! hand, as `budget::seam` is; `db/seam_tests.rs` holds the tests.

use std::sync::atomic::{AtomicU64, Ordering};

use crate::key::Seq;

/// The newest seq readers may see (`Core::visible`).
#[derive(Debug)]
pub(crate) struct Published(AtomicU64);

impl Published {
    pub(super) fn new(seq: Seq) -> Published {
        Published(AtomicU64::new(seq))
    }

    /// Makes every write up to `seq` visible: whoever loads `seq` sees all
    /// that was written before this call. Writer mutex held.
    #[inline(always)]
    pub(super) fn publish(&self, seq: Seq) {
        seam(Point::BeforePublish);
        self.0.store(seq, Ordering::Release);
    }

    #[inline(always)]
    pub(super) fn load(&self) -> Seq {
        self.0.load(Ordering::Acquire)
    }
}

/// Where a [`seam`] lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Point {
    /// Between the loads of the version and of `visible`, in `Core::pin`
    /// and `DbIter::new`.
    PinLoads,
    /// After the load of `visible` in `Db::snapshot`.
    SnapshotLoaded,
    /// After the load of `visible` in `Snapshots::register_iter`.
    IterLoaded,
    /// In a refill of an iterator's memtable cursor, which has loaded the
    /// memtable and not read it yet.
    CellRefill,
    /// In a flush, its table written and not installed; no lock held but, for
    /// `Db::flush` in `Inline` and `Manual` mode, the writer mutex.
    FlushBuilt,
    /// In a flush, its table installed and the memtable not yet handed over.
    /// State lock held.
    FlushInstalled,
    /// Before the store of `visible`.
    BeforePublish,
    /// Before each step of `Db::compact_all`, no lock held but
    /// `Core::manual` (and, but in `Threads` mode, the writer mutex).
    CompactAllStep,
    /// After each compaction of `Core::compact_sync`, no lock held but, except
    /// in `Threads` mode, the writer mutex.
    CompactStep,
    /// In the compaction worker, after a purge it was asked for, no lock held.
    WorkerPurged,
}

/// Runs the step a unit test armed at `point`. Nothing outside unit tests.
#[inline(always)]
pub(crate) fn seam(point: Point) {
    #[cfg(test)]
    armed::run(point);
    #[cfg(not(test))]
    let _ = point;
}

#[cfg(test)]
pub(super) use armed::at_seam;

#[cfg(test)]
mod armed {
    use std::cell::RefCell;

    use super::Point;

    type Step = (Point, Box<dyn FnOnce()>);

    thread_local! {
        static STEP: RefCell<Option<Step>> = const { RefCell::new(None) };
    }

    /// Runs `f` the next time this thread reaches `point`, once. One step
    /// is armed at a time.
    pub(in super::super) fn at_seam(point: Point, f: impl FnOnce() + 'static) {
        STEP.with(|s| *s.borrow_mut() = Some((point, Box::new(f))));
    }

    pub(super) fn run(point: Point) {
        // Taken before it runs: the step may reach seams itself.
        let step = STEP.with(|s| s.borrow_mut().take_if(|(p, _)| *p == point));
        if let Some((_, f)) = step {
            f();
        }
    }
}
