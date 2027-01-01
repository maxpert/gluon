//! Planted bugs: each proves that a test finds the bug it is for.

pub(crate) use canary::Canary;

/// Planted bugs for the canary tests, compiled only with `RUSTFLAGS='--cfg
/// gluon_canary'`. A planted bug applies to the calling thread only.
#[cfg(gluon_canary)]
pub mod canary {
    use std::cell::Cell;

    /// One planted bug.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Canary {
        /// The cache's insert skips its existing-key check, so a key inserted
        /// twice is charged and linked twice.
        CacheInsertSkipsExisting,
        /// A get on a shell falls back to loading the table's whole metadata
        /// region.
        ShellReloadsRegion,
        /// A promotion may evict other tables to make room.
        PromotionEvicts,
        /// A filter page not in the block cache counts as "absent".
        FilterMissIsAbsent,
        /// Descent skips a rule (a child's last entry equals the parent's
        /// separator).
        DescentSkipsSeparator,
        /// Metadata pages are admitted `Normal`, not `Meta`.
        MetaAdmittedNormal,
        /// The shell charge omits the root frame.
        ShellChargeOmitsRoot,
        /// `DbIter`'s resolution ignores the read seq and takes each key's
        /// newest version.
        IterIgnoresSnapshot,
        /// A visible tombstone advances to the key's next version instead of
        /// skipping the key (an older version reappears).
        IterTombstoneAdvances,
        /// `DbIter` treats `upper_bound` as inclusive.
        IterUpperInclusive,
        /// The purge ignores the deferred inputs' `Weak` counts and deletes
        /// inputs a reader still holds.
        PurgeIgnoresWeak,
        /// A compaction hands its inputs to the deferred list before its
        /// manifest edit is synced.
        DeferBeforeEditSynced,
        /// A flush does not `retire` the memtable it drops.
        RetireSkipped,
        /// `retire` charges the reader-held share without releasing the
        /// memtables counter.
        RetireKeepsMemtableCharge,
        /// The reverse resolver keeps a key's oldest visible version instead
        /// of its newest.
        RevKeepsOldest,
        /// The reverse resolver decides a key at a page boundary without
        /// the previous page (it ignores `CONT_PREV`): the pending canary.
        RevIgnoresContPrev,
        /// The reverse merge orders equal user keys by source alone (it
        /// ignores the seq).
        RevMergeIgnoresSeq,
        /// A direction switch does not skip the current key (it is returned
        /// twice).
        RevSwitchNoSkip,
        /// The memtable's reverse refill restarts at its position inclusive (a
        /// duplicate entry).
        MemRevInclusive,
        /// A flush drops the point versions only a registered iterator needs.
        FlushPointsIgnoreIters,
        /// A flush prunes the range tombstones only a registered iterator
        /// needs.
        FlushRangesIgnoreIters,
        /// `Db::iter` loads its seq before it takes the lock it registers it
        /// under.
        IterSeqOutsideLock,
        /// An iterator that goes on in the table of a handed-over memtable
        /// skips the versions of its key it had not read yet.
        IterResumeSkipsKey,
        /// The fragmenter's `insert` keeps only the newest sequence of each
        /// fragment it adds to.
        SingleSeqFragment,
        /// `MemFrags::insert` prunes the lists of the leaves it rewrites to
        /// their newest sequence.
        PruneInMemtable,
        /// `cover` treats a fragment's `end` as inclusive.
        InclusiveEnd,
        /// `cover` treats a key shorter than the starts' common prefix, that
        /// is a prefix of it, as equal to the prefix (it searches the empty
        /// rest of the key).
        PrefixShortKey,
        /// `cover` treats a key that diverges above the starts' common prefix
        /// as below every start.
        PrefixAboveAsBelow,
        /// `TableBounds` treats an `Exclusive` end as `Inclusive`.
        ExclusiveAsInclusive,
        /// `next_after` compares `smallest > largest` whatever the pointer's
        /// end kind (it skips a neighbour that starts at an exclusive end).
        PointerSkipsTouching,
        /// The load does not compare the extended bounds and the `rd_*` values
        /// with the manifest's tag 8 record.
        RdSkipsManifestMatch,
        /// The section's decode skips the canonical-form check (touching
        /// fragments with equal lists are accepted).
        RdAcceptsEqualTouching,
        /// Recovery's last sequence ignores `rd_max_seq` (it takes the point
        /// entries' `max_seq` only).
        RdLastSeqPointOnly,
        /// The writer stores the entry cache's `range_epoch` after it
        /// publishes `visible`. Planted on the writing thread; with it, the
        /// writer reaches `entry_cache::Point::CanaryPublished` between the
        /// publish and the epoch store.
        EpochAfterPublish,
        /// The entry cache's probe skips the epoch test (`as_of <
        /// range_epoch`). Planted on the reading thread.
        ProbeIgnoresEpoch,
        /// A get skips a source's tombstones when its filter rejects the key.
        CoverAfterFilter,
        /// A get returns a point version without comparing it with the cover
        /// of its own source.
        NoEarlyStopCompare,
        /// A scan takes a level's fragments from its point cursor's table.
        LevelFragsFromCursor,
        /// A tag 8 record written by flush or compaction carries the table's
        /// point bounds, not its extended bounds.
        BoundsIgnoreFragments,
        /// A fragment spanning an output cut goes only to the first output.
        ClipDropsPiece,
        /// `Output::record` writes `rd: None` and the output no section.
        CarryDropsFragments,
        /// A flush prunes every list to its newest sequence, ignoring live
        /// snapshots.
        FlushPruneIgnoresSnapshot,
        /// `LoadedTable::load` decodes the section before it charges it, on
        /// every path.
        RdEngineChargeAfterDecode,
        /// A frame the engine gives back to its wired frame arena goes onto
        /// the free list twice (planted on the giving thread, through
        /// `gluon_sys::WiredFrames::plant_double_handout`), so one slot can be
        /// handed out to two pages at once.
        ArenaDoubleHandout,
        /// The block cache's S3-FIFO never moves an entry from the small FIFO
        /// to the main FIFO: every entry the small FIFO evicts goes to the
        /// ghost, whatever its frequency. Planted on the thread that inserts.
        S3fifoNeverPromotes,
        /// The floor drop drops `gc_seq` although a table deeper than the
        /// output level meets the fragment's range.
        DropWithDataBeneath,
        /// The version drop tests a version against the newest covering
        /// sequence, not against `gc_seq` (the newest at or below `oldest`),
        /// so it drops versions a snapshot still reads.
        GcIgnoresOldest,
        /// The input skip uses the run's newest sequences, not `gc_seq`.
        SkipIgnoresSnapshot,
        /// The version drop reads the list after the floor drop, not `M`, so
        /// versions a dropped floor covered come back.
        GcAfterFloorDrop,
        /// The input skip compares the run's `gc_seq` with `L.max_seq` only,
        /// not with `L.rd_max_seq`.
        SkipIgnoresRdSeq,
        /// A `Corruption` a compaction reads from an input table poisons the
        /// store.
        IsolatePoisons,
        /// The compaction worker retries a pick refused for an isolated table
        /// at once, counting each refusal, while nothing changes.
        RefusalBusyLoops,
        /// A job that failed on a corrupt input leaves its outputs on disk.
        KeepsFailedOutputs,
        /// Repair's salvage finds a table's frames through its index instead of
        /// walking their region.
        RepairTrustsIndex,
        /// Repair drops a lost value whose key and seq are known instead of
        /// making it a point tombstone at that seq.
        RepairSkipsTombstone,
        /// Repair moves its inputs to `lost/` before `CURRENT` switches to the
        /// new manifest.
        RepairMovesBeforeCommit,
        /// The merge zeroes a version above `oldest`. Must fail
        /// `seq0_compaction`.
        Seq0AboveOldest,
        /// The merge zeroes although `Job::bottom` is false. Must fail
        /// `seq0_compaction`.
        Seq0NotBottom,
        /// The merge zeroes a kept point tombstone. Must fail
        /// `seq0_compaction`.
        Seq0Tombstone,
        /// The bottom compaction keeps the fragment floor (the floor drop does
        /// not run) while it zeroes. Must fail `seq0_compaction`.
        Seq0KeepsFloor,
        /// The merge zeroes at the bottom although `Options::lean_pages` is
        /// false. Must fail `seq0_compaction`.
        Seq0IgnoresOption,
    }

    thread_local! {
        static PLANTED: Cell<Option<Canary>> = const { Cell::new(None) };
    }

    /// Plants `c` on this thread (`None` clears it).
    pub fn plant(c: Option<Canary>) {
        PLANTED.with(|p| p.set(c));
    }

    /// The bug planted on this thread.
    pub fn planted() -> Option<Canary> {
        PLANTED.with(|p| p.get())
    }
}

/// Without `--cfg gluon_canary` nothing is ever planted, and every check
/// below folds to `false`.
#[cfg(not(gluon_canary))]
pub(crate) mod canary {
    #[allow(dead_code)]
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Canary {
        CacheInsertSkipsExisting,
        ShellReloadsRegion,
        PromotionEvicts,
        FilterMissIsAbsent,
        DescentSkipsSeparator,
        MetaAdmittedNormal,
        ShellChargeOmitsRoot,
        IterIgnoresSnapshot,
        IterTombstoneAdvances,
        IterUpperInclusive,
        PurgeIgnoresWeak,
        DeferBeforeEditSynced,
        RetireSkipped,
        RetireKeepsMemtableCharge,
        RevKeepsOldest,
        RevIgnoresContPrev,
        RevMergeIgnoresSeq,
        RevSwitchNoSkip,
        MemRevInclusive,
        FlushPointsIgnoreIters,
        FlushRangesIgnoreIters,
        IterSeqOutsideLock,
        IterResumeSkipsKey,
        SingleSeqFragment,
        PruneInMemtable,
        InclusiveEnd,
        PrefixShortKey,
        PrefixAboveAsBelow,
        ExclusiveAsInclusive,
        PointerSkipsTouching,
        RdSkipsManifestMatch,
        RdAcceptsEqualTouching,
        RdLastSeqPointOnly,
        EpochAfterPublish,
        ProbeIgnoresEpoch,
        CoverAfterFilter,
        NoEarlyStopCompare,
        LevelFragsFromCursor,
        BoundsIgnoreFragments,
        ClipDropsPiece,
        CarryDropsFragments,
        FlushPruneIgnoresSnapshot,
        RdEngineChargeAfterDecode,
        ArenaDoubleHandout,
        S3fifoNeverPromotes,
        DropWithDataBeneath,
        GcIgnoresOldest,
        SkipIgnoresSnapshot,
        GcAfterFloorDrop,
        SkipIgnoresRdSeq,
        IsolatePoisons,
        RefusalBusyLoops,
        KeepsFailedOutputs,
        RepairTrustsIndex,
        RepairSkipsTombstone,
        RepairMovesBeforeCommit,
        Seq0AboveOldest,
        Seq0NotBottom,
        Seq0Tombstone,
        Seq0KeepsFloor,
        Seq0IgnoresOption,
    }

    #[inline(always)]
    pub(crate) fn planted() -> Option<Canary> {
        None
    }
}

/// Whether the canary bug `c` is planted on this thread.
#[inline(always)]
pub(crate) fn planted(c: canary::Canary) -> bool {
    canary::planted() == Some(c)
}
