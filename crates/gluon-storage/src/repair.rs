//! Offline repair of a closed store.
//!
//! [`repair`] is for a store that no longer opens, or in which
//! [`Db::verify`](crate::Db::verify) found damage. `gluon-fsck --repair` calls
//! it. The store must be closed.
//!
//! It keeps every entry that still verifies, from every table (a damaged table
//! page by page) and from the write-ahead log. It merges them into new tables in
//! one level, installs a new manifest and moves the original files to `lost/`.
//! [`RepairReport`] says what was lost. Try it first with
//! [`RepairOptions::dry_run`], which reports the same and writes nothing.
//!
//! # What to expect
//!
//! - **The original files stay in `lost/`.** Repair deletes no original that
//!   it has not copied there. Delete `lost/` yourself once you no longer need
//!   it. The disk must have room for the new tables beside the old ones.
//! - **Old data can come back.** Where a deletion was lost, an older version of
//!   the key can show again. [`RepairReport::possible_resurrection`] lists the
//!   ranges, and [`RepairReport::leftover_risk`] is set when the manifest had to
//!   be rebuilt.
//! - **A repair that failed can be run again.** It returns an error and leaves
//!   the old store in place, except for damaged log segments that it had already
//!   moved to `lost/`. The next run counts those as lost.
//! - **An unreadable spot costs only what is on it.** A page of a table that
//!   the device cannot read is treated as a damaged one: everything else is
//!   kept and its keys are reported lost. A device or a table file that does
//!   not read at all fails the repair, and so does any failed write.
//! - **After the new manifest is in place, nothing fails the repair.** An
//!   original that could not be moved is listed in [`RepairReport::not_moved`].
//!   There is one exception: if the sync of the directory right after the switch
//!   fails, [`repair`] returns an error although the store is already repaired.
//!   Opening it, or repairing again, loses nothing more.
//!
//! # Memory
//!
//! Repair works within the background share of the budget in
//! [`RepairOptions::open`] and returns [`Error::OverBudget`], before it writes
//! anything, when the merge cannot fit. A merge that fits only without the memory
//! for compression dictionaries writes its tables without them. Two things are
//! not counted: the one large value being copied (up to 64 MiB) and the
//! operations replayed from the log.

// Implementation notes.
//
// [`repair`] is a library function, like RocksDB's `RepairDB`; `gluon-fsck
// --repair` only calls it. It salvages every entry that still verifies,
// from every table (a damaged one page by page) and from the WAL, merges
// them by (user key, seq) into a fresh layout in one level, installs a new
// manifest and moves the originals to `lost/`. Originals are never
// deleted.
//
// # Fixed by the interface
//
// - **The budget.** Repair's working memory (a group window per cursor, the
//   salvaged range tombstones and the encoder) is checked against the
//   background share of [`RepairOptions::open`]
//   ([`crate::budget::background_reserve`]; the share of the write mode those
//   options open in, without the dictionary terms in no-dictionary mode): the
//   merge is a compaction. When the encoder fits that share only without
//   dictionaries, the outputs are written without them. When it does not fit
//   then either, [`repair`] returns [`Error::OverBudget`] before it writes
//   anything.
//   The one large value being copied (up to 64 MiB) and the replayed log's
//   operations are not in that check, so a repair can use more than the share.
// - **[`KeyRange`]** bounds are both inclusive (a lost key page's keys may
//   include its neighbours' boundary keys, through tie runs); `None` is
//   unbounded. A range-delete span `[start, end)` is reported as
//   `lower = start`, `upper = end`.
// - **The output level:** every output table is in one level, at least 1,
//   and every other level is empty; which level is free.
// - **`lost_name`:** the file name under `<dir>/lost/` an original was
//   moved to (in a dry run, would be moved to), so a dry run's report
//   equals a real run's except for [`RepairReport::dry_run`].
//
// # Moving and copying the originals
//
// - **No read of an input when it moves.** Open's `move_in` reads the last
//   page of a file through a new descriptor before it renames it: under Linux
//   errseq a sync through a new descriptor can miss a writeback error, so a
//   stray table it never read could land in `lost/` incomplete, and the read
//   is its only check. That reason does not apply to repair's inputs: repair
//   has read every page of each one it could, and salvaged what verified into
//   synced outputs; the original in `lost/` is evidence, not the store's data.
//   A damaged input may not read at all (EIO on its footer), so repair's moves
//   do not read: they sync each file before the commit (a failed sync fails
//   the repair, the old store intact) and only rename after it. Nor do they
//   compare an input with the files already in `lost/` (open's dedupe, which
//   reads both): an input of the manifest's version is not a copy of a file
//   there, and on the manifest-lost path a leftover that is one only costs a
//   second copy in `lost/`.
// - **After the commit** a failed rename, removal or directory sync is listed
//   in [`RepairReport::not_moved`] and the repair goes on. A rename that
//   returned but whose directory sync failed is listed too (its table keeps
//   its `lost_name`): a power loss may bring the file back under its old name,
//   where open deals with it.
// - **Copies before the commit.** The old manifests and every WAL segment that
//   lost bytes (the tail's bytes past its last good record, a segment the
//   chain stops in and every one after it, a damaged segment newer than the
//   tail) are copied into `lost/` through open's `copy_in` (synced, entry
//   synced, a copy already there reused). After the commit each such original
//   is removed rather than moved, its copy standing for it (as open deletes a
//   table `lost/` already holds), except the sealed tail, which the seal
//   rewrote: it is moved. A segment that lost nothing is moved after the
//   commit; a crash before that lets open delete it, which loses nothing (its
//   records are in the outputs).
//
// # Order of the steps
//
// - **The outputs get their table names last,** right before the manifest that
//   lists them, all of them finished and synced. Until then they are `build-`
//   files, which open and the next repair delete. A run killed in the merge so
//   leaves no output that a manifest-lost repair would read: it skips the log's
//   records at or below the highest seq of any table, and an output that holds
//   high seqs would hide records whose own output was never written. Left open:
//   a crash that keeps only some of these renames.
// - **Segments open would refuse are moved before the commit.** Every old
//   segment is off the new chain and below the new floor segment, so
//   `Db::open` with `paranoid_checks` refuses the repaired store while one of
//   them with a bad header that holds a record is in `wal/` (open's
//   `below_damaged`). Each such segment (see `set_aside`: a damaged one newer
//   than the old tail, the floor segment when no chain reads from it, one
//   below the chain found on the manifest-lost path, one below the old floor)
//   is moved into `lost/` before the commit, as open's `move_in` moves a file
//   (synced, renamed, `lost/` synced, then `wal/`), before the old tail is
//   sealed and the new floor segment created. It is not copied first, nor
//   touched after the commit. A crash before the commit leaves the old store
//   as open itself would leave it with that segment set aside: open (without
//   `paranoid_checks`) treats a damaged segment that is missing as it treats
//   one it copies aside, and reads the same. When the segment is the floor (no
//   chain reads) the old store did not open before the repair, and does not
//   after such a crash either ("floor segment missing" instead of "bad
//   header"); a rerun repairs it.
// - **Below the chain found on the manifest-lost path**, a segment that holds
//   a record counts whole in [`WalRepair::bytes_lost`]: without a chain to it
//   its records' seqs cannot be checked against the tables'. This only arises
//   when a segment's header is damaged or its link to the chain is broken; a
//   store whose chain reads from its lowest segment has none.
// - **No source sync after a failed `lost/` sync.** A failed sync of `lost/`
//   before the commit fails the repair at once. After the commit, once one has
//   failed, no later step syncs `lost/` or a source directory (the store
//   directory, `wal/`), so a file renamed into `lost/` is never left under
//   neither name; every file renamed or removed from then on is listed in
//   [`RepairReport::not_moved`].
// - **A failed directory sync inside the commit.** The commit is
//   `ManifestWriter::create`'s rename of `CURRENT.tmp` onto `CURRENT`,
//   then its `sync_dir` of the store directory. If that `sync_dir` fails,
//   [`repair`] returns `Err` although the live store is already the
//   repaired one (the rename has happened; a power loss may or may not
//   undo it). Nothing is lost either way: `Db::open` succeeds on the store
//   as it is (repaired, the originals not yet moved, which open deals
//   with as after a crash past the commit), and a rerun of [`repair`]
//   succeeds too, losing nothing more. Only `gluon-fsck --repair`'s exit
//   code (2, "failed") is misleading in that case.
//
// # What a rerun counts as lost
//
// - **`lost/` is the durable record of a set-aside segment.** A repair that
//   fails or crashes after the moves of set-aside segments and before the
//   commit leaves the damaged segments in `lost/` and the old store live. A
//   rerun counts each WAL segment in `lost/` that such a repair set aside as
//   still lost, whole, as the first run did, and does not move it again
//   (`lost_still_lost`): one not in `wal/` that may hold a record and is
//   numbered at or above the live manifest's WAL floor, or, on the
//   manifest-lost path, any. A segment still in `wal/` is counted from there,
//   and from a copy of it in `lost/` only by how much the copy is longer
//   (below). After a commit the new floor lies above every old segment, so
//   nothing is counted twice; the new floor is also numbered above every
//   segment counted this way (a crash right after those moves may have left
//   the manifest's `next_file` below the moved segment). A segment open set
//   aside that meets the rule counts too (conservative), and so does every old
//   segment in `lost/` if the manifest is lost after a committed repair.
//   Several files in `lost/` of one segment number count once, the longest.
// - **A segment with no record loses nothing**, on every path: the "no chain
//   reads" count of each segment at or above the floor (for example the
//   header-only floor segment a failed repair created), the segments after the
//   one a chain stops in, the segments below the chain, and the `lost/` count.
//   "No record" means read whole and found to hold none; a segment that does
//   not read, or that has a WAL version 1 header, counts (`may_hold_record`).
//   These reads are uncharged and bounded to one segment at a time, as the
//   check below the chain.
//
// # The trimmed tail
//
// - **A trimmed tail's lost bytes are counted from its `lost/` copy.**
//   Before the commit, repair copies the damaged tail whole into `lost/`
//   and then trims `wal/<tail>` to its records (the seal). A rerun after a
//   repair that failed or crashed after the seal and before the commit reads a
//   clean tail, so `lost_still_lost` counts, for each segment number still in
//   `wal/`, how much the longest `lost/` copy of it is longer than `wal/n`. An
//   untrimmed copy differs by 0, so nothing the rerun counts from `wal/n`
//   itself is counted twice. The floor rule holds here too (only numbers at or
//   above the live manifest's WAL floor, or any on the manifest-lost path), so
//   a rerun after a committed repair reports no WAL loss. The difference
//   counts without a record check, as the first run's count of the tail
//   (`segment length - end of the records`) does, so the two agree exactly. A
//   `wal/n` whose length cannot be read counts as 0 B long (conservative).
//   Only numbers counted whole (not in `wal/`) raise `lost_aside_max`; the new
//   numbers lie above one still in `wal/` already, through the names in
//   `wal/`.
//
// # The new floor segment's link
//
// - **The new floor segment always links to the old chain when one was
//   found.** With `prev = 0`, when the chain stopped before its tail (a bad
//   record in a middle segment), a failure or crash before the commit would
//   leave it in `wal/`, numbered above every other segment, as a chain head.
//   Open and a rerun's `find_chain` would then take it for the tail and fail
//   ("no predecessor"), and the rerun would merge no WAL record. So its `prev`
//   is the chain's last segment `T` (`WalRead`'s `link`), and its `prev_end`
//   is one of two values:
//   - **The chain stops before `T`:** one byte past `T`'s end, so that the
//     link can never be crossed. Unless open's walk of the old store reaches
//     `T`: there the link is the one a rollover would have made, and a marker
//     keeps the manifest-lost path from crossing it (below).
//   - **The chain reaches `T` but its seq does not continue to
//     `last_seq`, so it is not sealed:** where `T`'s records end.
//
//   Before the commit, a lenient open and a rerun find the old chain with
//   one empty segment after it. The replay reports errors segment by
//   segment, in order, and every segment before `T` keeps its successor.
//   So both stop exactly where they stopped before, with the same error
//   text. The rerun counts the new segment as holding no record. After the
//   commit the segment is the manifest's floor. `find_chain` stops at the
//   floor without following its `prev`, and a one-segment chain's replay never
//   reads `prev_end`. That holds while the manifest reads. The manifest-lost
//   path tries every segment as a floor and does follow the link, into the old
//   segments still in `wal/`; the replay-boundary rule (below) is what keeps
//   it from replaying past a damaged record there.
//
//   The paragraph above, "before the commit, a lenient open and a rerun
//   ... stop exactly where they stopped before", holds when their walk
//   starts at or below the stop. It does not for a `rebuild_manifest` repair
//   whose chain, from the lowest segment, stops in an obsolete segment below
//   the live manifest's floor. Open walks from that floor, reads `T` whole and
//   crosses into `w`, where one byte past `T`'s end would fail it. "The link
//   open crosses" below handles it.
//
//   **Alternatives that would need a change to open:**
//   - **Creating the segment under a temporary name and renaming it into
//     place.** If the rename runs before the switch of `CURRENT`, a crash
//     between the two leaves the same chain head. If it runs after, a crash
//     between the two leaves the new manifest's floor missing, and open
//     refuses it unless it learns the temporary name. That is a change to
//     open.
//   - **Open and repair ignoring a header-only, unlinked, highest
//     segment.** This changes how open finds the chain for every store,
//     including stores that never ran repair.
//
//   The "no chain reads" branch still creates the segment with `prev = 0`:
//   there is no chain to link to. The old store did not open there before
//   the repair either, and a rerun counts the header-only segment as 0 B.
// - **The manifest-lost path benefits too.** Without the link, a rerun would
//   find the leftover segment's one-segment chain and count every old segment
//   as lost (an over-report). The test is `repair_review5_lowest.rs`. Its
//   leftover output tables hold the WAL records, so no key was lost there.
// - **After a committed repair whose originals were not all moved, if the
//   manifest is then lost**, the manifest-lost path can follow the new
//   floor segment's link back into the old segments. With every old
//   segment still there, it counts their lost bytes again: an
//   over-report. But this is not only an over-report. If the removals ran in
//   ascending order, a removal of the damaged segment `j` followed by a failed
//   or cut removal of a later one would leave `w → T → … → j + 1`, a chain
//   from the floor `j + 1`: the replay would merge the records past the
//   damaged one, a state that never existed (a hole, then present keys). The
//   replay-boundary rule (below) keeps such a state from being merged,
//   whatever was removed.
//
// # The order of the removals: defence in depth
//
// These order the removals of the old segments. The invariant does not rest on
// them (see the replay-boundary rule below); they are there so that, in the
// common case, the old segments left in `wal/` are the lowest ones, and a
// later rebuild meets the damaged record itself and keeps the records before
// it rather than discarding the chain.
//
// **The pass.** After the commit, the old segments leave `wal/` in one
// pass in descending number order, moves and removals together, and the
// first failed rename or removal stops the pass (`retire_old_wal`).
// Each of them is made durable (`wal/` synced) before the next one is issued,
// and one that cannot be made durable (a removal whose sync cannot run or
// fails, a move `LostDir::rename_reserved` reports `Moved::NotDurably`) stops
// the pass too. The repair still returns `Ok`: the failed segment and every
// one not attempted are listed in [`RepairReport::not_moved`]. Two
// consequences:
// - **Open's step 9 also removes in descending order** (`db.rs`, with a
//   sync of `wal/` after each removal; it already stopped at its first
//   failure, returning it). The leftovers of a stopped pass are below the
//   next open's floor, and that open removes them. The test is
//   `repair_review6_later.rs`, test 1.
// - **The segments that lost nothing are in the same pass**, moved, not
//   only the removed ones. A rerun moves the leftovers with this same pass
//   (`repair_review6_later.rs`, test 2). The cost: a move is one
//   `LostDir::rename_reserved` per segment, so `lost/` and `wal/` are
//   synced once per moved segment rather than once in all, and `wal/`
//   once per removed segment. Repair runs offline; open's step 9 syncs
//   `wal/` once per segment it removes, which is none or a few on an open
//   that follows no repair.
//
// # The replay-boundary rule
//
// **The invariant:** once a repair has committed, no sequence of later
// faults lets a repair or an open replay a WAL record that lies past a
// damaged record of the old chain. It rests on this rule, not on which
// removals or moves of the old segments survived (no order is enough: a failed
// sync of `wal/` can drop a removal for good).
//
// **The rule.** On the manifest-lost path (`WalFloor::Lowest`), a chain
// replay whose first error is at a segment boundary
// (`wal::ReplayStop::Boundary`: a successor's `prev_end` outside the
// segment; its `first_seq` not the seq after the segment's records up to
// that `prev_end`; or a header that changed after the chain was found;
// or a link into a marked floor segment, below) merges none of the records it
// read before the boundary. Every one of them with an op above the tables' max
// seq counts in [`WalRepair::bytes_lost`], beside the rest of the segment it
// stopped in, and the segments holding them are copied into `lost/` before the
// commit like every segment that lost bytes. The replay is then retried with
// the segment after the boundary as its floor (`find_chain` from it walks the
// same chain, from there), and again at each later boundary; each retry's
// floor lies above the last one's, so this ends. Only the replay that does not
// stop at a boundary keeps its records. `lost()` follows from `bytes_lost`: a
// discarded part with no record above the tables' max seq lost nothing a table
// does not hold, so it is not forced. A replay that stops at a damaged record
// inside a segment (`wal::ReplayStop::Record`) keeps its records up to that
// record and loses the rest of its chain: it is never retried, since every
// record after it lies past a damaged record.
//
// A missing segment inside a walk is not a replay at all: `find_chain`
// refuses that floor and the next one up is tried, so a chain is replayed
// only from a floor its walk reaches exactly, and the segments below it
// are never replayed (they are counted whole when they hold a record). The
// first segment of a chain whose own `prev` is missing is normal (its
// predecessor was flushed and deleted), not a boundary error.
//
// **Consequences.**
// - **Any boundary, not only one before a repair-created floor segment.**
//   A repair's floor segment cannot be told from the engine's by its bytes
//   (a header-only segment also follows a rollover and a crash). The
//   engine never writes a link that fails: a rollover's `prev_end` is the
//   segment's end, and its `first_seq` the seq after its records. So a
//   boundary error is a repair's link or damage to a link, and in neither
//   case are the records before it known to continue into the ones after
//   it. The cost is not only an over-report: at a boundary made by damage (a
//   truncated segment, say) the records before it are intact, acknowledged
//   writes, and they are dropped: counted in `bytes_lost`, copied into `lost/`
//   (never deleted), but not merged. Only the part before the boundary is
//   dropped; the records after it are merged by the retry. At a repair's link
//   the records before it are the old chain's, which that repair merged into
//   its outputs or counted lost, so dropping them again loses nothing and
//   counts them a second time (an over-report).
// - **The unsealed-tail link** (`w → (T, e)`: the chain reaches `T`, but its
//   seq does not continue to `last_seq`) **is a boundary error.** The link is
//   made exactly when `T`'s next seq is not `last_seq + 1`, and `w`'s
//   `first_seq` is `last_seq + 1`, so a replay across it always fails the seq
//   check, having read `T` only up to `e`. On the manifest-lost path that
//   chain then merges nothing. That loses no record a table does not hold:
//   `last_seq` is above every seq of the chain there, and the engine's
//   manifests never name a `last_seq` above their own chain's (a flush's edit
//   names its memtable's last seq, below the first seq of its floor segment),
//   so a table holds a seq above every record of the chain, and the
//   manifest-lost path merges only records above the tables' max seq. After
//   the commit the outputs hold what the first run merged; a later count of
//   those records is an over-report. The test `unsealed_tail_rerun…` is this
//   case: the rerun merges and counts no record, as the reference does, and
//   counts `T`'s bytes past `e` as the reference counts its tail's.
// - **The chain-stop link names one byte past `T`'s end.** With `T`'s length,
//   a replay across `w → T` would read every record of `T` and then rely on
//   the seq check, which passes when `last_seq` is `T`'s last seq (possible on
//   the manifest-lost path, where `last_seq` may be the tables' max seq). One
//   byte past the end fails the `prev_end` check before any record of `T` is
//   read, whatever the seqs. It is used only for the stores where nothing else
//   reads that `prev_end`: open's walk from the live manifest's floor `F`
//   stops at or before the chain's stop, which is so when `F` is at or below
//   the segment the chain stopped in (always on the manifest path, where the
//   chain starts at `F`), and when no manifest reads (open fails before its
//   walk). After the commit `w` is the manifest's floor, whose `prev` neither
//   `find_chain` nor `verify_chain` follows. Otherwise, see "the link open
//   crosses" below.
// - **Buffering, not two passes.** `read_wal` gathers each replay's ops
//   into an arena (`WalOps`, one per attempt), and the merge reads only
//   the last attempt's, after it returns, so no record reaches the merge
//   before the replay has ended. A boundary stop drops its attempt's
//   arena before the retry builds the next. No memory is added: one arena
//   is held at a time, outside the budget as open's replay holds its
//   memtable.
// - **The manifest path** needs none of this. There the floor is the
//   manifest's `log_number` and every record is replayed as open replays it.
//
// # The link open crosses, and the floor marker
//
// - **The link open crosses.** When the chain stops before its tail `T` in a
//   segment below the live manifest's floor `F` (a `rebuild_manifest` repair,
//   which walks from the lowest segment, of a store whose damage is in an
//   obsolete segment), open's walk of the old store starts above the stop and
//   reaches `T`. The new floor segment `w` then links to `T` as a rollover
//   would: `prev_end` where `T`'s records end, read now as open reads a tail
//   (`tail_end`), and `first_seq` the seq after them. Repair's `last_seq` is
//   raised to that seq minus one when below (those seqs were used, by records
//   it lost), so `w`'s `first_seq` stays `last_seq + 1`, as the repaired
//   store's open needs. Open of the old store after a failed run then reads
//   `T` to where it read it as its tail, then an empty tail `w` with the same
//   seq: it reads what it read before (`repair_review9_floor` tests 1 and 2,
//   `repair_review9_marker` test 1 with live records in `T`). `F` comes from
//   the live manifest, read on the `rebuild_manifest` path for this alone; one
//   that does not read is no floor (open fails before its walk), and the link
//   stays one byte past `T`'s end.
// - **The floor marker.** Such a link is crossable by its bytes, so it does
//   not give the guarantee the extra byte gives. Repair marks `w` instead: an
//   empty file `lost/<w:016x>.repair-floor`, created and synced, and `lost/`
//   synced, after `w` (so that it never names a free number) and before the
//   manifest. Only repair reads it: on the manifest-lost path a replay that
//   reaches a link into a marked segment stops there, as at a boundary
//   (`replay_attempt`), drops what it read and is retried from `w`. Nothing
//   removes a marker once the commit may have happened. Every error after the
//   marker's creation and before the commit removes it (best effort): an error
//   in creating or syncing it always (the manifest is untouched), a failed
//   install only when the live manifest still names the old floor afterwards
//   (one with `log_number == w` is the repair's, and the marker stays). A
//   marker left anyway (a crash in that window, or the removal failing) is
//   ignored while a live manifest reads with its `log_number` below `w`: a
//   committed repair leaves the floor at `w` or above, so that repair never
//   committed. `lost/` is the place because nothing there is deleted, and the
//   name parses as no store file, so open, verify and `lost_still_lost` pass
//   over it. New numbers lie above every marked one. Rejected: a flag in `w`'s
//   header (its reserved field must be 0, or open refuses the header, a format
//   change), and keeping the extra byte with open learning to cross it (a
//   change to open).
// - **The retry**, above in "the rule". `repair_review9_floor` test 3 and
//   `repair_review9_marker` test 3 pin it.
// - **The copies** (the segments a boundary stop drops are copied into `lost/`
//   before the commit) are kept per attempt; `repair_review9_floor` test 4
//   pins this.
//
// **Why the invariant holds.** Let `O` be the old segments a committed
// repair leaves to its pass, all below its new floor segment `w`; the old
// chain `c_1 < … < c_k = T` (the one the repair read), its first damaged
// record in `j = c_i`.
//
// 1. **The only way in.** Every walk (`wal::find_chain`) starts at the
//    newest segment with a valid header and follows `prev` links. The
//    segments from `w` up were created by this repair or later (an open's
//    new segment, a rollover, a rerun's floor segment), and each links to
//    one at or above `w`, except `w` itself, whose `prev` is `T` (or 0).
//    So a walk that starts at or above `w` enters `O` only through
//    `w → T`, and its replay, which goes up the chain, crosses that link
//    after every segment of `O` on the walk.
// 2. **What the link is.** `w`'s link is one of: none (`prev = 0`, no
//    chain read); the sealed tail's (the chain read cleanly from its floor
//    to `T`, and `T` was trimmed to its records before the commit, so no
//    damaged record lies on it at all); the unsealed-tail or the chain-stop
//    one, each a boundary error on every replay that reaches it (above); or
//    the link open crosses, whose `w` is marked, durably, before the commit,
//    so that on the manifest-lost path every replay that reaches it stops
//    there as at a boundary. No marker of a committed repair is ever removed.
// 3. **A walk across a chain-stop, unsealed-tail or marked link.** The replay
//    stops at its first error. If that is a damaged record inside a segment of
//    `O`, every record kept precedes it on the walk, and a stop at a damaged
//    record is never retried. If it is a boundary inside `O` (damage to a
//    link), the retry is a walk of a part of `O` from the segment after it, to
//    which this step applies again. Otherwise the replay reaches `w → T`, a
//    boundary: it drops every record it read (all in `O`) and is retried from
//    `w`, whose chain holds no segment of `O`, so it merges the records from
//    `w` up (written after the commit) and none of `O`. So if `j` is on the
//    walk the replay stops there, keeping what the first run kept; if `j` is
//    gone (removed, moved, or a removal of a later segment lost by a crash or
//    a failed sync) no replay merges a record of `O` after `j`'s place. This
//    holds for any subset of `O` left in `wal/`, whatever order the removals
//    ran or survived in.
// 4. **A walk that does not cross `w → T`.** Either its floor is at or
//    above `w` (every manifest-path walk after the commit; a manifest-lost
//    walk once `T`, or a segment between the floor and `T`, is gone, since
//    `find_chain` then refuses every floor below `w`): no segment of `O`
//    is replayed, and one holding a record is counted whole, an over-report.
//    Or the walk starts inside `O`, which needs every segment from `w` up gone
//    or with a bad header. The engine never removes its newest segment, so
//    only damage to those headers gets there (below).
// 5. **Before the commit** the manifest's floor `F` is the old one. When
//    `F` is at or below the segment the chain stopped in (always on the
//    manifest path), open's replay, and a rerun's, stops at the old
//    chain's first error exactly where it stopped before, never reaching the
//    extra byte. When `F` lies above it, `w`'s link is the one a rollover
//    makes, so open reads `T` and then an empty tail with the seq it read
//    before, and a manifest-path rerun merges what the reference merges. A
//    manifest-lost rerun walks from the lowest segment again and stops where
//    the first run stopped, below the link.
//
// **Residuals**, each needing faults beyond one removal or crash:
// - a second damaged record inside `O` after the commit (bit rot), with
//   `j` gone: the replay stops there, before the link, and keeps the
//   records between `j`'s place and it;
// - every segment from `w` up losing its header: a walk can start inside
//   `O`, and with `j` gone `T` is a clean tail;
// - the sealed link with old segments left over is the leftover risk
//   ([`RepairReport::leftover_risk`]): their records are real, but the outputs
//   may have dropped a tombstone that shadowed them;
// - the old chain from `j` up all left in `wal/` (the pass and each later
//   open's step 9 failing at each removal from `T` down, the manifest then
//   lost) with records written from `w` up: the replay stops at `j` and
//   loses them (counted, copied into `lost/`); it merges nothing past `j`
//   (`repair_review9_marker` test 2, last case);
// - a marker left by a repair that never committed (a crash between the
//   marker and the commit, or its removal failing) is told apart from a
//   committed repair's only while a live manifest reads. It takes a crash in
//   that window plus the real loss of the manifest (no manifest reads, not
//   `rebuild_manifest` forcing the path): if an open of the old store removed
//   the segments below its floor (`j` among them) before the loss, and no
//   flush moved the floor past `w`, a rebuild reaches the marked link and
//   drops the old store's records from `F` to `T` (counted, copied into
//   `lost/`) while keeping those from `w` up. It merges nothing past a damaged
//   record; dropping is the side the rule takes (`repair_review9_marker` test
//   2 pins that a marker counts when no manifest reads);
// - the link open crosses ignores damage in `T` past its records: a
//   strict open of the old store after a failed run reads `T` to where its
//   records end and opens, as a lenient open does, where a strict open
//   before the run refused `T`'s proven damage. `T`'s bytes are in `lost/`
//   (copied before the commit, as every segment after a stop that holds a
//   record);
// - when `T`'s next seq is not above the repair's `last_seq` (a table
//   above the WAL's tail), `w`'s `first_seq` stays `last_seq + 1` and the old
//   store does not open after a failed run, as with the unsealed-tail link.
//
// # ILV tables
//
// An ILV table is salvaged per key page, as a runs table: its inline
// entries and tombstones, and each out-of-line value only when every
// covered page it touches passes this key page's `rhash` (the page
// numbers from its own head). Neither the map nor any other key page is read.
// Choices:
//
// - The cursor's window starts up to 16 pages before the key page it
//   reads (the format bound on the carried page), so one read holds the
//   carried page, the key page and its own pages.
// - A value whose bytes cross from the carried page into the own pages is
//   copied into one buffer of the cursor (at most one value, 64 KiB, charged
//   with the cursor's window in step 3); every other value is lent from the
//   window, as on a runs table.
// - With no footer, a key page is tried with `FLAG_ILV` clear and set
//   while the group region's end is found (before the merge); the parsed
//   key pages must agree, else the table is one lost range and is never
//   read. A footer-less ILV table's window is `16 + window_pages(64, …)`.
// - [`TableRepair::unreferenced_value_bytes`] counts, on an ILV table,
//   exactly the value pages no surviving key page covers: the pages of a
//   stretch the walk could not parse, after the stretch's first page (the key
//   page the walk expected there), less every page a surviving key page covers
//   (its carried page and its own pages; a key page up to 16 pages later may
//   carry one, so a page is counted once the walk is 16 pages past it), and
//   never a damaged key page (a stretch page whose trailer still names it a
//   key page of this table: value pages have no trailer).
//
// # Codec tables
//
// A codec-4 table's key pages parse under its footer's codec context. A
// packed entry (kind 2 or 5) is salvaged only decoded: its stored bytes
// verified (as any value's), its slot's dictionary read at the cursor's
// open and checked (F14), the value decoded (F6, F7, F9) into the
// cursor's buffer and written raw. Otherwise its value is lost: a point
// tombstone at its seq (`values_lost`) and a lost range holding its key
// (adjacent ones coalesce). With no footer the directory is lost with
// it: each key page parses under the codec its own trailer and `aux`
// give (so its raw entries are salvaged); its slot-0 packed entries need
// no dictionary and are still decoded from verified bytes, and those of
// slots 1 and up are lost. The cursor's decoder, decoded value and
// dictionaries are charged with its window in step 3; a codec-0 table
// adds nothing, and a footer-less one is charged the decoder and decoded
// value (its codec is unknown).
//
// # Whose log it is
//
// The log's checksums are keyed by the store (`StoreKey`). The key comes
// from the manifest whenever one reads, `rebuild_manifest` or not, and
// then so does the identity of the rebuilt store; else from the tables and
// the segments (`rebuilt_identity`); a store of which nothing names a
// key gets a new one (`LogKey`). Every segment of another store is left
// out: moved to `lost/` after the commit with the old segments, named in
// [`RepairReport::left_out`], and no loss of this store. Its name in
// `lost/` is reserved with the tables', so a dry run reports the same one.
//
// # Unreadable spots
//
// Every read of a table that the salvage makes goes through [`SpotFile`].
//
// - **A bad spot** is a read that fails with an error that a device gives for
//   the sectors asked ([`is_spot`]). The range is read again page by page,
//   each page a few times, and a page that still fails reads as zeros. Zeros
//   verify as no page of any kind, and a value or dictionary page is only used
//   if its bytes hash right, so from there on the page is a damaged one, on
//   the same path, with the same report.
// - **A lost device** can give that same error for every read. So after a bad
//   spot another page of the file must read ([`SpotFile::other_reads`]); if
//   none does, the repair fails, before the commit. That page must come from
//   the device, not from the OS page cache, so the file system must be an
//   uncached one ([`repair`]). This also fails the repair for one table that
//   does not read anywhere: move that file away, and the next repair reports
//   its whole range lost.
// - **Every other error** (no such device, a stale handle, a timeout, no
//   permission) fails the repair at once. So does any error of a write or a
//   sync: those never go through `SpotFile`.
// - **A spot may fail on one read and not on another.** Each read is judged on
//   its own; a key page that a later read of the window brings in again is
//   verified again before it is used ([`TableReader::next`]).
// - The log and the manifest are not covered: one that does not read fails the
//   repair (`rebuild_manifest` does without the manifest).
//
// # What a repair refuses, and its codec
//
// - **Files of several stores** and nothing to say which one the directory
//   is: `InvalidArgument` that names the keys and their files, before
//   anything is written. Without a manifest, that is a tie: as many files,
//   and as many tables, of two keys (`rebuilt_identity`). With one, it
//   is a manifest whose key no table and no segment carries, beside files
//   of another (`refuse_strays`). A repair by the manifest still goes on
//   when a file that the manifest needs is too damaged to say whose it is:
//   it salvages that file or reports it lost. With `rebuild_manifest` it
//   is refused, and the error points to the repair by the manifest.
// - **A log segment that lost its header**, and holds no record of the
//   store, may be the store's own: it is lost, never "another store's"
//   (`Whose::Unknown`). It is counted in [`WalRepair::bytes_lost`],
//   copied into `lost/` before the commit as every segment that lost bytes,
//   and named in [`RepairReport::left_out`].
// - **A footer that fails to read** (an I/O error, not a damaged one) fails
//   the repair where the tables come from their footers: the table would
//   be left out for good, a whole table for one page. A repair that takes
//   them from the manifest goes on and salvages the table without its
//   footer.
// - **The outputs have the layout and the bottommost codec of
//   [`RepairOptions::open`]**, whatever the inputs had: nothing lies below
//   them. They are encoded on the caller's thread. They are cut by their
//   raw size, not by the stored one as a compaction's: a dry run, which
//   encodes nothing, reports the same outputs. So a compressed one is
//   smaller than `table_bytes`.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::fmt::Write as _;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering as Atomic};

use gluon_simd::Kernels;

use crate::batch::{BatchIter, BatchOp};
use crate::budget::{self, Ledger};
use crate::compaction::{self, DropRule, ENTRY_OVERHEAD, Encode, MAX_LEVELS, Output, TargetSize};
use crate::compress::{Codec, WriteMode};
use crate::db::{self, LostDir, Moved, Options};
use crate::error::{Error, Result};
use crate::fs::{AlignedBuf, BlockBuf, Fs, ReadableFile};
use crate::key::{Kind, Seq};
use crate::manifest::{self, Identity, ManifestWriter, TableMeta, VersionState};
use crate::page::{
    self, Canary, Cutoffs, KeyPageView, LargePages, LargeRef, MAX_RUN_PAGES, ObjectIdentity,
    PAGE_SIZE, PAGE_TYPE_DATA, PageBuf, PageEntry, TableContext, ValueKind, ValueLoc, planted,
};
use crate::table::table_path;
use crate::table2::{self, Footer, PAGE_TYPE_RANGE_DEL, SalvagedFrag};
use crate::wal::{self, ReplayEvent, StoreKey, WalWriter};

/// What [`repair`] does.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct RepairOptions {
    /// The options the repaired store will be opened with: the memory
    /// budget (its background share bounds repair's working memory, except
    /// the value being copied and the replayed log), the output cut (`table_bytes`), the value layout and the codec of the
    /// repaired tables (`compression.bottommost_codec`, else
    /// `compression.codec`), whatever the old ones had, and the inline
    /// limits (`inline_value_max`, `old_version_inline_max`) to use when
    /// neither a footer nor the manifest says otherwise.
    pub open: Options,
    /// Salvage and report only: no file is created, changed or moved.
    pub dry_run: bool,
    /// Take the manifest-lost path (every `*.gtb` in the directory,
    /// identity from its footer) even when the manifest reads.
    pub rebuild_manifest: bool,
}

impl RepairOptions {
    /// A real repair (not a dry run) through the manifest when it reads.
    pub fn new(open: Options) -> RepairOptions {
        RepairOptions {
            open,
            dry_run: false,
            rebuild_manifest: false,
        }
    }
}

impl Default for RepairOptions {
    fn default() -> Self {
        RepairOptions::new(Options::default())
    }
}

/// A range of user keys. Both bounds are inclusive; `None` is unbounded.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct KeyRange {
    /// The first key; `None` is unbounded.
    pub lower: Option<Vec<u8>>,
    /// The last key; `None` is unbounded.
    pub upper: Option<Vec<u8>>,
}

impl KeyRange {
    /// Whether `key` lies in the range.
    pub fn contains(&self, key: &[u8]) -> bool {
        self.lower.as_deref().is_none_or(|l| l <= key)
            && self.upper.as_deref().is_none_or(|u| key <= u)
    }
}

/// What repair did with one input table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableRepair {
    /// The table's file number (`{number:016x}.gtb`).
    pub number: u64,
    /// Its level, when known (from the manifest); `None` on the
    /// manifest-lost path.
    pub level: Option<usize>,
    /// Point entries (puts and tombstones) salvaged whole: key, seq and
    /// value verified.
    pub entries_recovered: u64,
    /// Entries whose key and seq verified but whose value did not (a run
    /// page or a large extent; a packed value that did not decode, or whose
    /// dictionary failed its check or went with the footer). Each became a
    /// point tombstone at its seq.
    pub values_lost: u64,
    /// Key ranges whose entries were lost with their key page, one per
    /// lost key page (or run of adjacent lost key pages), bounded by the
    /// neighbouring key pages or index level 0; also each run of
    /// adjacent packed entries whose values were lost, from its first key
    /// to its last.
    pub lost_ranges: Vec<KeyRange>,
    /// Whether any of the table's range tombstones were lost.
    pub range_dels_lost: bool,
    /// In an interleaved table, the bytes of the value pages that no
    /// surviving key page uses. 0 in a table of the runs layout.
    pub unreferenced_value_bytes: u64,
    /// The file name under `<dir>/lost/` the original was moved to (in a
    /// dry run: would be moved to); `None` when its move failed (it is in
    /// [`RepairReport::not_moved`]) or the file was missing.
    pub lost_name: Option<String>,
}

/// What repair did with the WAL.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WalRepair {
    /// WAL records merged into the output.
    pub records_merged: u64,
    /// Bytes of the WAL chain from the first bad record to its end, and
    /// every byte of a segment newer than the chain's tail whose header is
    /// bad although a record in it proves it was synced (its records are not
    /// salvaged). And every byte of a segment longer than its header whose
    /// header does not verify and which holds no record of this store; it is
    /// in [`RepairReport::left_out`] too.
    pub bytes_lost: u64,
}

/// Why a table or a WAL segment was left out of the repair.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LeftOutReason {
    /// It is another store's: a table whose footer names another store
    /// UUID, or a WAL segment whose header names another store's key and
    /// which holds no record of this store.
    ForeignStore,
    /// Its identity could not be read: a table whose footer does not parse,
    /// or a WAL segment with bytes after a header that does not verify, none
    /// of them a record of this store.
    UnreadableIdentity,
}

/// A file left out of the repair: a table (manifest-lost path), or a WAL
/// segment of another store or of nobody knows which, on any path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LeftOutTable {
    /// Its file name in the store directory; `wal/{n:016x}.log` for a WAL
    /// segment.
    pub name: String,
    /// Why it was left out.
    pub reason: LeftOutReason,
    /// The file name under `<dir>/lost/` it was moved to (would be, in a
    /// dry run); `None` when it was left where it was.
    pub lost_name: Option<String>,
}

/// What [`repair`] found and did.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepairReport {
    /// The manifest was rebuilt from the tables' footers (it did not read,
    /// or [`RepairOptions::rebuild_manifest`]).
    pub manifest_rebuilt: bool,
    /// The report of a dry run: nothing was written.
    pub dry_run: bool,
    /// One per input table, ascending by number.
    pub tables: Vec<TableRepair>,
    /// What was merged from the log, and what was lost of it.
    pub wal: WalRepair,
    /// The tables and WAL segments that were left out.
    pub left_out: Vec<LeftOutTable>,
    /// Every lost key range and every range-delete span whose fragments
    /// were lost: older versions may show through there.
    pub possible_resurrection: Vec<KeyRange>,
    /// True whenever `manifest_rebuilt`: an obsolete compaction input left
    /// on disk could bring deleted keys or overwritten values back.
    pub leftover_risk: bool,
    /// The output tables' file numbers, ascending.
    pub output_tables: Vec<u64>,
    /// The highest seq seen anywhere: the new manifest's `last_seq`.
    pub last_seq: u64,
    /// The originals repair could not move to `lost/` after the commit
    /// point, as paths relative to the store directory (a table
    /// `{n:016x}.gtb`, a WAL segment `wal/{n:016x}.log`, a manifest
    /// `MANIFEST-…`), ascending. A failed move does not fail the repair: the
    /// file stays where it was (the next `Db::open` moves an unreferenced
    /// table to `lost/`, and deletes an old segment or manifest, whose bytes
    /// repair merged or copied into `lost/` before the commit), and
    /// [`RepairReport::lost`] is true. A table so listed has no `lost_name`.
    ///
    /// Also listed: a file whose rename into `lost/` (or, for one copied
    /// there before the commit, whose removal) returned but whose directory
    /// sync after it failed. It is where the rename put it (a table keeps
    /// its `lost_name`), but a power loss may bring it back under its old
    /// name, where the next `Db::open` deals with it as above.
    pub not_moved: Vec<String>,
}

impl RepairReport {
    /// Whether anything at all of this store was lost: an entry or a key
    /// page, a value, a range tombstone, WAL bytes, or a file left out
    /// because its identity was unreadable; or an original not moved to
    /// `lost/` ([`RepairReport::not_moved`]). A table or a WAL segment of
    /// another store left out is not this store's data and does not count.
    pub fn lost(&self) -> bool {
        self.tables
            .iter()
            .any(|t| t.values_lost > 0 || !t.lost_ranges.is_empty() || t.range_dels_lost)
            || self.wal.bytes_lost > 0
            || !self.not_moved.is_empty()
            || self
                .left_out
                .iter()
                .any(|t| t.reason == LeftOutReason::UnreadableIdentity)
    }

    /// The report as one JSON object (for `gluon-fsck --repair --json`):
    /// the field names above as keys, `lost` added; keys of a
    /// [`KeyRange`] as lowercase hex strings (`null` when unbounded),
    /// `LeftOutReason` as `"foreign_store"` or `"unreadable_identity"`.
    pub fn to_json(&self) -> String {
        let mut s = String::new();
        let _ = write!(
            s,
            "{{\"manifest_rebuilt\":{},\"dry_run\":{},\"tables\":[",
            self.manifest_rebuilt, self.dry_run
        );
        for (i, t) in self.tables.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{{\"number\":{},\"level\":", t.number);
            match t.level {
                Some(l) => {
                    let _ = write!(s, "{l}");
                }
                None => s.push_str("null"),
            }
            let _ = write!(
                s,
                ",\"entries_recovered\":{},\"values_lost\":{},\"lost_ranges\":",
                t.entries_recovered, t.values_lost
            );
            json_ranges(&mut s, &t.lost_ranges);
            let _ = write!(
                s,
                ",\"range_dels_lost\":{},\"unreferenced_value_bytes\":{},\"lost_name\":",
                t.range_dels_lost, t.unreferenced_value_bytes
            );
            json_opt_str(&mut s, t.lost_name.as_deref());
            s.push('}');
        }
        let _ = write!(
            s,
            "],\"wal\":{{\"records_merged\":{},\"bytes_lost\":{}}},\"left_out\":[",
            self.wal.records_merged, self.wal.bytes_lost
        );
        for (i, t) in self.left_out.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            s.push_str("{\"name\":");
            json_str(&mut s, &t.name);
            s.push_str(",\"reason\":");
            json_str(
                &mut s,
                match t.reason {
                    LeftOutReason::ForeignStore => "foreign_store",
                    LeftOutReason::UnreadableIdentity => "unreadable_identity",
                },
            );
            s.push_str(",\"lost_name\":");
            json_opt_str(&mut s, t.lost_name.as_deref());
            s.push('}');
        }
        s.push_str("],\"possible_resurrection\":");
        json_ranges(&mut s, &self.possible_resurrection);
        let _ = write!(
            s,
            ",\"leftover_risk\":{},\"output_tables\":[",
            self.leftover_risk
        );
        for (i, n) in self.output_tables.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{n}");
        }
        let _ = write!(s, "],\"last_seq\":{},\"not_moved\":[", self.last_seq);
        for (i, n) in self.not_moved.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            json_str(&mut s, n);
        }
        let _ = write!(s, "],\"lost\":{}}}", self.lost());
        s
    }
}

/// `v` as a JSON string, escaped (RFC 8259 §7).
fn json_str(s: &mut String, v: &str) {
    s.push('"');
    for c in v.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(s, "\\u{:04x}", c as u32);
            }
            c => s.push(c),
        }
    }
    s.push('"');
}

fn json_opt_str(s: &mut String, v: Option<&str>) {
    match v {
        Some(v) => json_str(s, v),
        None => s.push_str("null"),
    }
}

/// A key bound as lowercase hex, `null` when unbounded.
fn json_key(s: &mut String, k: Option<&[u8]>) {
    match k {
        Some(k) => {
            s.push('"');
            for b in k {
                let _ = write!(s, "{b:02x}");
            }
            s.push('"');
        }
        None => s.push_str("null"),
    }
}

fn json_ranges(s: &mut String, rs: &[KeyRange]) {
    s.push('[');
    for (i, r) in rs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str("{\"lower\":");
        json_key(s, r.lower.as_deref());
        s.push_str(",\"upper\":");
        json_key(s, r.upper.as_deref());
        s.push('}');
    }
    s.push(']');
}

/// Repairs the closed store in `dir` (see the [module docs](self)). `Err` only
/// when repair cannot run: the store is open ([`Error::Busy`]), no table or
/// WAL can be identified, the files are of several stores and nothing says
/// which one is meant ([`Error::InvalidArgument`]), the merge cannot fit the
/// budget ([`Error::OverBudget`]), or an I/O error other than a table page that
/// the device cannot read. A failed repair leaves the
/// old store in place, but may have moved damaged log segments to `lost/`. A
/// store in which a newer build, or one from before the format was settled,
/// wrote anything is
/// [`Error::UnsupportedVersion`], before the first write.
///
/// `fs` should not read tables through the OS page cache: pass
/// [`StdFs::uncached`](crate::fs::StdFs::uncached), as `gluon-fsck` does. When
/// a page does not read, repair reads others of the same file to tell a bad
/// spot from a device that is gone. The page cache can answer those reads for
/// a device that is gone, and repair then reports every page that is not in the
/// cache as lost instead of failing.
///
/// The steps, on the caller's thread, in a fixed order:
///
/// 1. The store lock, as `Db::open` takes it (a dry run only tries an
///    existing `LOCK`, and creates nothing).
/// 2. The inputs: the manifest's version, or every table's footer. Each
///    table's footer and range-tombstone section are read first:
///    the merge needs every range tombstone before its first key. Then the
///    WAL, from the manifest's floor (or the lowest segment present), as
///    open replays it.
/// 3. The budget: the cursors' group windows, the salvaged range
///    tombstones and the encoder against the background share, with an
///    encoder without dictionaries if the one with them does not fit;
///    `OverBudget` before anything is written.
/// 4. The merge: one streaming pass over every table's group
///    region, salvaged page by page, and the WAL, writing the newest
///    visible version of each key into output tables of one level (in a
///    dry run, only counting them).
/// 5. The install: outputs synced under their `build-` names, `sync_dir`;
///    `lost/` created and its entry synced, every file to be moved synced, and the old
///    manifests and every WAL segment that lost bytes copied into `lost/`;
///    the old WAL tail sealed; the new WAL floor
///    segment synced; the outputs renamed to their final names, `sync_dir`;
///    the new manifest synced, `sync_dir`; `CURRENT` switched,
///    `sync_dir` (the commit); then every input table, the old WAL segments
///    and the old manifests are moved to `lost/` (those copied there are
///    removed instead). Nothing after the commit fails the repair: a file
///    not moved is reported in [`RepairReport::not_moved`]. Before the seal,
///    the WAL segments open would refuse once the new floor is above them (a
///    bad header, a record in them) are moved into `lost/`, not copied.
///
/// One exception to "a failed repair leaves the old store": a failed
/// `sync_dir` right after the switch of `CURRENT` returns `Err` while the live
/// store is already the repaired one. `Db::open` and a rerun both succeed with
/// no loss; only `gluon-fsck`'s exit code (2) is misleading.
pub fn repair(fs: Arc<dyn Fs>, dir: &Path, opts: &RepairOptions) -> Result<RepairReport> {
    let limits = opts.open.check()?;
    let dry = opts.dry_run;
    // 1. The lock, held to the end.
    let _lock = db::lock_store(&*fs, dir, dry)?;
    let ledger = Arc::new(Ledger::new(limits));
    let k = gluon_simd::kernels();
    let wal_dir = dir.join(db::WAL_DIR);
    let top = list_or_empty(&*fs, dir)?;
    let wal_names = list_or_empty(&*fs, &wal_dir)?;
    let lost_names = list_or_empty(&*fs, &dir.join(db::LOST_DIR))?;

    // Nothing below may touch a store another version wrote.
    let live = match read_manifest(&fs, dir) {
        Err(e @ Error::UnsupportedVersion { .. }) => return Err(e),
        // The manifest-lost path does not need it to read.
        Err(_) if opts.rebuild_manifest => None,
        r => r?,
    };
    // Whose store it is, before any record of the log is judged. The manifest
    // says when one reads, `rebuild_manifest` or not; else the tables' footers
    // and the segments do.
    let mut footers = Footers::default();
    if live.is_none() || opts.rebuild_manifest {
        footers = read_footers(&fs, dir, &top)?;
    }
    let store = match &live {
        Some(st) => Some((st.identity, true)),
        None => rebuilt_identity(&fs, dir, &wal_names, &footers)?,
    };
    let (identity, proven) = store.unwrap_or_else(|| (Identity::generate(&*fs), false));
    let log = LogKey {
        key: StoreKey::of(&identity.store_uuid),
        named: store.is_some(),
        proven,
    };
    refuse_newer(&fs, dir, &top, &wal_names, live.as_ref(), log.key, k)?;
    if let Some(st) = &live {
        refuse_strays(
            &fs,
            dir,
            &top,
            &wal_names,
            st,
            log.key,
            opts.rebuild_manifest,
        )?;
    }

    // 2. The inputs.
    // Where open walks the old store from, read even when `rebuild_manifest`
    // forces the manifest-lost path (only the new floor segment's link depends
    // on it). A manifest that does not read is none: open fails on it before
    // its walk.
    let live_floor = live.as_ref().map(|st| st.log_number);
    let manifest = live.filter(|_| !opts.rebuild_manifest);
    let rebuilt = manifest.is_none();
    let mut plan = match &manifest {
        Some(st) => plan_from_manifest(&fs, dir, st, &opts.open, k)?,
        None => plan_from_footers(&fs, dir, footers, &identity, &opts.open, k)?,
    };
    let table_seq_max = plan.inputs.iter().map(|t| t.max_seq).max().unwrap_or(0);
    let wal_floor = match &manifest {
        Some(st) => WalFloor::Manifest(st.log_number),
        None => WalFloor::Lowest(table_seq_max),
    };
    let walr = read_wal(
        &fs,
        dir,
        log,
        &wal_names,
        &lost_names,
        wal_floor,
        live_floor,
    )?;
    if rebuilt && plan.inputs.is_empty() && walr.segments == 0 {
        return Err(Error::InvalidArgument(format!(
            "repair: {}: no table and no WAL segment can be identified",
            dir.display()
        )));
    }
    let last_seq = manifest
        .as_ref()
        .map_or(0, |st| st.last_seq)
        .max(table_seq_max)
        .max(walr.max_seq)
        // A link open crosses continues the old tail's seqs.
        .max(walr.compat.map_or(0, |next| next.saturating_sub(1)));

    // 3. The budget: the background share of the write mode the
    // options open in: without the dictionary terms in no-dictionary mode, as
    // the store itself charges. When the need passes it with dictionaries, the
    // outputs are written without them; the share stays the same.
    let mut mode = budget::write_mode(&opts.open);
    let share = {
        let (f, c) = budget::reserve_terms_in(&opts.open, mode);
        f.saturating_add(c)
    };
    let mut encoder = budget::repair_encode_term(&opts.open, mode);
    let windows: u64 = plan
        .cursors
        .iter()
        .map(|c| {
            c.iter()
                .map(|&i| cursor_bytes(&plan.inputs[i]))
                .max()
                .unwrap_or(0)
        })
        .sum();
    // Every range tombstone the merge holds: the tables' and the WAL's.
    let frag_bytes: u64 = plan
        .frags
        .iter()
        .chain(&walr.frags)
        .map(|f| (f.start.len() + f.end.as_ref().map_or(0, Vec::len) + 64) as u64)
        .sum();
    let merge_bytes = windows.saturating_add(frag_bytes);
    if mode == WriteMode::Dictionaries && merge_bytes.saturating_add(encoder) > share {
        mode = WriteMode::NoDictionary;
        encoder = budget::repair_encode_term(&opts.open, mode);
    }
    if merge_bytes.saturating_add(encoder) > share {
        return Err(Error::OverBudget(format!(
            "repair: {} cursors need {windows} B of group windows (with each ILV cursor's \
             owned buffer and each codec cursor's decoder, decoded value and dictionaries), \
             the range tombstones {frag_bytes} B and the encoder {encoder} B, above the \
             background share of {share} B",
            plan.cursors.len()
        )));
    }

    // Numbers above every one in use or present.
    let base = db::present_max(&top, &wal_names, &lost_names)
        .unwrap_or(0)
        .max(
            manifest
                .as_ref()
                .map_or(0, |st| st.next_file.saturating_sub(1)),
        )
        // Above the segments a failed run set aside in lost/ and counted again
        // here, so that after this commit the new floor lies above them and no
        // later run counts them a third time.
        .max(walr.lost_aside_max.unwrap_or(0))
        // Above every segment a floor marker names, so that a marker never
        // names a segment of a later run.
        .max(
            lost_names
                .iter()
                .filter_map(|n| parse_floor_marker(n))
                .max()
                .unwrap_or(0),
        )
        .checked_add(1)
        .ok_or_else(|| Error::corruption("repair: file number counter overflow"))?;

    // The tables a killed flush, compaction or repair was writing: no manifest
    // names one, and open deletes them too. Before the merge, which may need
    // their space. Best effort.
    if !dry {
        for n in top.iter().filter(|n| is_build_name(n)) {
            let _ = fs.remove(&dir.join(n));
        }
    }

    // 4. The merge.
    let mut sink = Sink {
        fs: &fs,
        dir,
        dry,
        identity,
        table_opts: opts.open.table_options(),
        encode: output_encode(&opts.open, mode),
        ledger: &ledger,
        table_bytes: opts.open.table_bytes.max(1),
        key_limit: budget::output_key_limit(opts.open.table_bytes),
        next: base,
        numbers: Vec::new(),
        metas: Vec::new(),
        cur: None,
    };
    plan.frags.extend(walr.frags);
    let merged = merge(&fs, dir, k, &mut plan, walr.ops, last_seq, &mut sink);
    // The numbers of the new floor segment `w` and manifest `m`, taken before
    // anything of the old store is touched.
    let taken = merged.and_then(|()| {
        let w = db::alloc_number(&mut sink.next)?;
        Ok((w, db::alloc_number(&mut sink.next)?))
    });
    let (w, m) = match taken {
        Ok(t) => t,
        Err(e) => {
            sink.discard();
            return Err(e);
        }
    };
    let output_tables = sink.numbers.clone();
    let metas = std::mem::take(&mut sink.metas);
    let next_file = sink.next;

    // The files that go to lost/, and their names there (reserved before
    // anything else takes one, so that a dry run reports the same names).
    let table_moves: Vec<String> = plan
        .inputs
        .iter()
        .filter(|t| !t.missing)
        .map(|t| t.name.clone())
        .chain(
            plan.left_out
                .iter()
                .filter(|t| t.reason == LeftOutReason::UnreadableIdentity)
                .map(|t| t.name.clone()),
        )
        .collect();
    let mut lost = LostDir::new(&*fs, dir, &ledger, &lost_names);
    let table_to = lost.reserve(&table_moves);
    // Another store's segments, moved like every old segment, and named in the
    // report.
    let others: Vec<String> = wal_names
        .iter()
        .filter(|n| db::parse_log_name(n).is_some_and(|s| walr.others.contains(&s)))
        .cloned()
        .collect();
    let other_to = lost.reserve(&others);
    // The segments of nobody knows which store, by their names in lost/. They
    // are among those that lost bytes, so copied there (below) under a name
    // chosen then: the same one, unless a run that never committed left the
    // copy there already.
    let mut unknown_lost: BTreeMap<String, String> = {
        let names: Vec<String> = wal_names
            .iter()
            .filter(|n| db::parse_log_name(n).is_some_and(|s| walr.unknown.contains(&s)))
            .cloned()
            .collect();
        let to = LostDir::new(&*fs, dir, &ledger, &lost_names).reserve(&names);
        names.into_iter().zip(to).collect()
    };
    // The old manifests and every WAL segment that lost bytes are copied into
    // lost/ before the commit (a crash after it lets open delete the
    // originals); after the commit those originals are removed, their copies
    // standing for them. The chain's tail, sealed before the commit, is moved
    // after it like every other segment.
    let seal = match walr.tail {
        Some((t, end, next_seq)) if next_seq == last_seq.saturating_add(1) => Some((t, end)),
        _ => None,
    };
    let wal_all: Vec<(String, u64)> = wal_names
        .iter()
        .filter_map(|n| db::parse_log_name(n).map(|s| (n.clone(), s)))
        .collect();
    // The segments open would refuse once the new floor segment is above them
    // are moved into lost/ before the commit (as open itself sets them aside),
    // neither copied nor touched after it.
    let aside = |s: &u64| walr.set_aside.contains(s);
    let wal_aside: Vec<String> = wal_all
        .iter()
        .filter(|(_, s)| aside(s))
        .map(|(n, _)| n.clone())
        .collect();
    let wal_copies: Vec<String> = wal_all
        .iter()
        .filter(|(_, s)| walr.lost_segs.contains(s) && !aside(s))
        .map(|(n, _)| n.clone())
        .collect();
    // Moved: every segment not copied, and the sealed tail (no longer the
    // bytes of its copy). Removed: the other copied ones.
    let moved_seg = |s: u64| !walr.lost_segs.contains(&s) || seal.is_some_and(|(t, _)| t == s);
    let wal_moves: Vec<String> = wal_all
        .iter()
        .filter(|(_, s)| !aside(s) && moved_seg(*s) && !walr.others.contains(s))
        .map(|(n, _)| n.clone())
        .collect();
    let wal_removes: Vec<String> = wal_all
        .iter()
        .filter(|(_, s)| !aside(s) && !moved_seg(*s))
        .map(|(n, _)| n.clone())
        .collect();
    let manifests: Vec<String> = top
        .iter()
        .filter(|n| db::parse_manifest_name(n).is_some())
        .cloned()
        .collect();

    let mut not_moved: Vec<String> = Vec::new();
    let mut other_lost: BTreeMap<String, Option<String>> = others
        .iter()
        .cloned()
        .zip(other_to.iter().cloned().map(Some))
        .collect();
    let table_moved: Vec<Option<String>> = if dry {
        table_to.into_iter().map(Some).collect()
    } else {
        // 5.1 The outputs are synced (each by its `finish`); their entries.
        fs.sync_dir(dir)?;
        // Every precondition of the moves is met before the commit, so that
        // nothing after it can fail the repair: `lost/` exists and its entry
        // is durable, and every file to be renamed into it is synced (its
        // bytes durable before its name moves, as open's `move_in`).
        let wal_wanted = !wal_moves.is_empty()
            || !wal_copies.is_empty()
            || !wal_aside.is_empty()
            || !others.is_empty();
        if !table_moves.is_empty() || wal_wanted || !manifests.is_empty() {
            lost.prepare()?;
        }
        for n in &table_moves {
            fs.sync_file(&dir.join(n))?;
        }
        for n in wal_moves.iter().chain(&others) {
            fs.sync_file(&wal_dir.join(n))?;
        }
        // M3: the copies, each synced and its entry synced.
        for n in &manifests {
            lost.copy_in(&dir.join(n), n)?;
        }
        for n in &wal_copies {
            let to = lost.copy_in(&wal_dir.join(n), n)?;
            if let Some(t) = unknown_lost.get_mut(n) {
                *t = to;
            }
        }
        // The segments open would refuse, moved (as open's `move_in`: each
        // synced, renamed, then `lost/` synced before `wal/`). Before the seal
        // and the new floor segment, so that a crash leaves the old store as
        // open would leave it, with them set aside; any failure here fails the
        // repair before the commit.
        if !wal_aside.is_empty() {
            let to = lost.reserve(&wal_aside);
            let lost_dir = dir.join(db::LOST_DIR);
            for (n, t) in wal_aside.iter().zip(&to) {
                fs.sync_file(&wal_dir.join(n))?;
                fs.rename(&wal_dir.join(n), &lost_dir.join(t))?;
                if let Some(u) = unknown_lost.get_mut(n) {
                    u.clone_from(t);
                }
            }
            fs.sync_dir(&lost_dir)?;
            fs.sync_dir(&wal_dir)?;
        }
        let table_pairs: Vec<(String, String)> = table_moves
            .iter()
            .cloned()
            .zip(table_to.iter().cloned())
            .collect();
        let early = planted(Canary::RepairMovesBeforeCommit)
            .then(|| lost.rename_reserved(dir, &table_pairs));
        // 5.2 The new WAL floor segment, then the new manifest; 5.3 CURRENT.
        if !fs.exists(&wal_dir) {
            fs.create_dir_all(&wal_dir)?;
            fs.sync_dir(dir)?;
        }
        // The floor segment continues the old chain when it can (its tail,
        // where its records end, and the seq after them): a crash before
        // the commit then leaves the old store's chain whole, the new
        // segment only an empty successor of its tail. The tail is sealed
        // first, as open seals it: a crashed process, or a failed sync, may
        // have left bytes of it that read but are not durable, which a sync
        // would not persist.
        //
        // When there is no tail to seal but a chain was found (it stops before
        // its tail, or the tail's seq does not continue to `last_seq`), the
        // floor segment still links to the chain's last segment
        // (`WalRead::link`), so that it is never a chain head with `prev = 0`
        // above the old floor: a crash or a failure before the commit leaves
        // open's chain, and a rerun's, the old one with an empty segment after
        // it. Open and the rerun then stop where they stopped before; with
        // `prev = 0` both took the new segment for the tail and found no chain
        // at all ("no predecessor"), and the rerun merged nothing. After the
        // commit the segment is the floor, whose `prev` nothing follows.
        let (prev, prev_end) = match (seal, walr.link) {
            (Some((t, end)), _) => {
                let end = wal::seal_recovered_keyed(&fs, dir, (t, end), log.key, &mut |_| {})?;
                (t, end)
            }
            (None, Some(link)) => link,
            (None, None) => (0, 0),
        };
        drop(WalWriter::create_keyed(
            &fs,
            dir,
            w,
            log.key,
            prev,
            prev_end,
            last_seq.saturating_add(1),
        )?);
        // A link open crosses is marked, durably, before the commit, so that
        // the manifest-lost path never merges a record across it (see the
        // notes at the top). After the segment, so that the marker never names
        // a number not yet taken.
        let marked = seal.is_none() && walr.compat.is_some();
        if marked {
            lost.prepare()?;
            let lost_dir = dir.join(db::LOST_DIR);
            let made = (|| -> Result<()> {
                let mut f = fs.create(&lost_dir.join(floor_marker_name(w)))?;
                f.sync()?;
                drop(f);
                fs.sync_dir(&lost_dir)?;
                Ok(())
            })();
            if let Err(e) = made {
                // The manifest is untouched, so the live one is the old one; a
                // marker left here would keep a later manifest-lost repair
                // from crossing a link the live store still uses.
                remove_floor_marker(&*fs, dir, w);
                return Err(e);
            }
        }
        let level = output_level(&opts.open, &metas);
        let mut levels = vec![Vec::new(); level + 1];
        levels[level] = metas;
        let snapshot = VersionState {
            levels,
            log_number: w,
            next_file,
            last_seq,
            identity,
        };
        // The outputs get their names only now, all of them finished: a run
        // killed in the merge leaves none that a later manifest-lost repair
        // would take for a table of the store. Such a table's seqs would hide
        // the log's records that only the missing outputs held.
        let placed = compaction::place_tables(&*fs, dir, output_tables.iter().copied())
            .and_then(|()| fs.sync_dir(dir).map_err(Error::from));
        if placed.is_err() {
            discard_outputs(&*fs, dir, &output_tables);
        }
        match placed.and_then(|()| ManifestWriter::create(&fs, dir, m, &snapshot)) {
            Ok(mw) => drop(mw),
            Err(e) => {
                // A marker of a repair that did not commit would keep a later
                // manifest-lost repair from crossing a link the live store
                // still uses; it goes when the live manifest is shown to be
                // the old one (best effort: a crash, or a failure here, leaves
                // it, and it is then ignored while a live manifest reads; see
                // the module docs). The install may have renamed onto CURRENT
                // before it failed: a live manifest with `log_number == w` is
                // the repair's, and its marker stays.
                if marked
                    && let Ok(Some(st)) = read_manifest(&fs, dir)
                    && st.log_number != w
                {
                    remove_floor_marker(&*fs, dir, w);
                }
                return Err(e);
            }
        }
        // 5.4 The originals to lost/. Past the commit nothing fails the
        // repair: a file not moved, or not durably, is listed in `not_moved`.
        let tables = early.unwrap_or_else(|| lost.rename_reserved(dir, &table_pairs));
        // The old segments, moved or removed, leave wal/ in one pass in
        // descending number order, and the first failure stops it. Defence in
        // depth: the replay- boundary rule, not this order, keeps a later
        // rebuild from replaying past a damaged record (see the notes at the
        // top).
        let mut wal_retire: Vec<(u64, String, Option<String>)> = {
            let to = lost.reserve(&wal_moves);
            let moves = wal_moves.iter().chain(&others).cloned();
            let moves = moves.zip(to.into_iter().chain(other_to).map(Some));
            let removes = wal_removes.iter().cloned().map(|n| (n, None));
            moves
                .chain(removes)
                .filter_map(|(n, to)| db::parse_log_name(&n).map(|s| (s, n, to)))
                .collect()
        };
        wal_retire.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let wal_done = retire_old_wal(&*fs, &mut lost, &wal_dir, &wal_retire);
        for ((_, n, _), m) in wal_retire.iter().zip(&wal_done) {
            if *m != Moved::Durably {
                not_moved.push(format!("{}/{n}", db::WAL_DIR));
            }
            if *m == Moved::Not
                && let Some(to) = other_lost.get_mut(n)
            {
                *to = None;
            }
        }
        let removed = remove_copied(&*fs, dir, &manifests, lost.sync_failed());
        for (n, m) in manifests.iter().zip(removed) {
            if m != Moved::Durably {
                not_moved.push(n.clone());
            }
        }
        table_pairs
            .into_iter()
            .zip(tables)
            .map(|((from, to), m)| {
                if m != Moved::Durably {
                    not_moved.push(from);
                }
                (m != Moved::Not).then_some(to)
            })
            .collect()
    };
    not_moved.sort();

    // The report.
    let mut lost_of: BTreeMap<String, Option<String>> =
        table_moves.iter().cloned().zip(table_moved).collect();
    let mut tables: Vec<TableRepair> = Vec::with_capacity(plan.inputs.len());
    let mut resurrection: Vec<KeyRange> = Vec::new();
    for t in &mut plan.inputs {
        let mut r = std::mem::replace(&mut t.rep, TableRepair::empty(t.number, t.level));
        if !t.missing {
            r.lost_name = lost_of.remove(&t.name).flatten();
        }
        resurrection.extend(r.lost_ranges.iter().cloned());
        if r.range_dels_lost
            && let Some(span) = &t.rd_span
        {
            resurrection.push(span.clone());
        }
        tables.push(r);
    }
    tables.sort_by_key(|t| t.number);
    resurrection.sort();
    resurrection.dedup();
    let mut left_out: Vec<LeftOutTable> = plan
        .left_out
        .into_iter()
        .map(|mut t| {
            if t.reason == LeftOutReason::UnreadableIdentity {
                t.lost_name = lost_of.remove(&t.name).flatten();
            }
            t
        })
        .collect();
    left_out.extend(other_lost.into_iter().map(|(n, lost_name)| LeftOutTable {
        name: format!("{}/{n}", db::WAL_DIR),
        reason: LeftOutReason::ForeignStore,
        lost_name,
    }));
    left_out.extend(unknown_lost.into_iter().map(|(n, to)| LeftOutTable {
        name: format!("{}/{n}", db::WAL_DIR),
        reason: LeftOutReason::UnreadableIdentity,
        lost_name: Some(to),
    }));
    Ok(RepairReport {
        manifest_rebuilt: rebuilt,
        dry_run: dry,
        tables,
        wal: WalRepair {
            records_merged: walr.records,
            bytes_lost: walr.bytes_lost,
        },
        left_out,
        possible_resurrection: resurrection,
        leftover_risk: rebuilt,
        output_tables,
        last_seq,
        not_moved,
    })
}

impl TableRepair {
    fn empty(number: u64, level: Option<usize>) -> TableRepair {
        TableRepair {
            number,
            level,
            entries_recovered: 0,
            values_lost: 0,
            lost_ranges: Vec::new(),
            range_dels_lost: false,
            unreferenced_value_bytes: 0,
            lost_name: None,
        }
    }
}

/// The names in `dir`, none if it does not exist.
fn list_or_empty(fs: &dyn Fs, dir: &Path) -> Result<Vec<String>> {
    match fs.list(dir) {
        Ok(v) => Ok(v),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Vec::new()),
        Err(e) => Err(e.into()),
    }
}

/// After the commit: removes the files `names` of `src`, each already
/// copied into `lost/` before the commit, then syncs `src` unless `no_sync` (a
/// sync of `lost/` failed, so no source directory is synced again; each
/// removal is then not durable). Never fails: returns, per file, whether it is
/// gone durably.
fn remove_copied(fs: &dyn Fs, src: &Path, names: &[String], no_sync: bool) -> Vec<Moved> {
    let mut out: Vec<Moved> = names
        .iter()
        .map(|n| match fs.remove(&src.join(n)) {
            Ok(()) => Moved::Durably,
            Err(_) => Moved::Not,
        })
        .collect();
    if out.contains(&Moved::Durably) && (no_sync || fs.sync_dir(src).is_err()) {
        for m in &mut out {
            if *m == Moved::Durably {
                *m = Moved::NotDurably;
            }
        }
    }
    out
}

/// After the commit: takes the old WAL segments `ops` (number, name in
/// `wal_dir`, and the reserved name in `lost/` for one moved, `None` for one
/// removed because `lost/` holds its copy) out of `wal_dir` in the order
/// given, which is descending by number. The first rename or removal that
/// fails stops the pass: it and every later one are [`Moved::Not`], so the
/// segments still in `wal_dir` are always the lowest ones of `ops` (see the
/// notes at the top, "The order of the removals").
///
/// Each step is durable before the next one is issued, so that the pass never
/// depends on a power loss keeping its directory operations in order. A move
/// is [`LostDir::rename_reserved`] on one file (`lost/` synced, then
/// `wal_dir`). A removal is followed at once by a sync of `wal_dir`. A step
/// that is not durable stops the pass too: a removal whose sync cannot run (a
/// sync of `lost/` has failed) or fails, and a move that
/// [`LostDir::rename_reserved`] reports [`Moved::NotDurably`]. That step is
/// [`Moved::NotDurably`], every later one [`Moved::Not`]. Never fails.
fn retire_old_wal(
    fs: &dyn Fs,
    lost: &mut LostDir<'_>,
    wal_dir: &Path,
    ops: &[(u64, String, Option<String>)],
) -> Vec<Moved> {
    let mut out = vec![Moved::Not; ops.len()];
    for ((_, name, to), m) in ops.iter().zip(&mut out) {
        *m = match to {
            Some(to) => lost
                .rename_reserved(wal_dir, &[(name.clone(), to.clone())])
                .first()
                .copied()
                .unwrap_or(Moved::Not),
            None => match fs.remove(&wal_dir.join(name)) {
                Ok(()) if !lost.sync_failed() && fs.sync_dir(wal_dir).is_ok() => Moved::Durably,
                Ok(()) => Moved::NotDurably,
                Err(_) => Moved::Not,
            },
        };
        if *m != Moved::Durably {
            break;
        }
    }
    out
}

/// `UnsupportedVersion` if a newer build wrote anything the store in `dir`
/// holds, before the repair creates, writes, renames or moves a file (a dry
/// run and `--rebuild-manifest` too): every manifest (the one `CURRENT` names
/// was read by [`read_manifest`]), every WAL segment, below the floor and past
/// its successor's `prev_end` included, and every page of every table, listed
/// in `live` or not. What is damaged, or does not read, is left to the
/// salvage. `key` is the store's, which judges the log's records.
///
/// Reads the WAL and the tables once more than the salvage does: one
/// segment, or `NEWER_SCAN_PAGES` pages, at a time.
fn refuse_newer(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    top: &[String],
    wal_names: &[String],
    live: Option<&VersionState>,
    key: StoreKey,
    k: &'static Kernels,
) -> Result<()> {
    for name in top.iter().filter(|n| db::parse_manifest_name(n).is_some()) {
        manifest::refuse_newer_file(fs, &dir.join(name))?;
    }
    for n in wal_names.iter().filter_map(|n| db::parse_log_name(n)) {
        wal::refuse_newer_segment(fs, dir, n, key, &mut |_| {})?;
    }
    let listed: BTreeMap<u64, ObjectIdentity> = live
        .into_iter()
        .flat_map(|st| st.levels.iter().flatten())
        .map(|m| (m.number, identity_of(m)))
        .collect();
    for name in top {
        let Some(number) = db::parse_table_name(name) else {
            continue;
        };
        let path = dir.join(name);
        if let Ok(f) = fs.open(&path) {
            table2::refuse_newer_table(&*f, &path, listed.get(&number).copied(), k)?;
        }
    }
    Ok(())
}

/// The identity the manifest records for table `m`.
fn identity_of(m: &TableMeta) -> ObjectIdentity {
    ObjectIdentity {
        store_uuid: m.store_uuid,
        origin_shard: m.origin_shard,
        object_id: m.number,
        nonce: m.nonce,
    }
}

/// The manifest's version, or `None` when it does not read (`CURRENT` or
/// the manifest missing or damaged). An I/O error other than a missing or
/// short file is returned, and so is `UnsupportedVersion`: another
/// version's manifest is not a lost one.
fn read_manifest(fs: &Arc<dyn Fs>, dir: &Path) -> Result<Option<VersionState>> {
    match manifest::recover(fs, dir) {
        Ok(st) => Ok(Some(st)),
        Err(Error::Io(e))
            if !matches!(
                e.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::UnexpectedEof | io::ErrorKind::InvalidData
            ) =>
        {
            Err(Error::Io(e))
        }
        Err(e @ Error::UnsupportedVersion { .. }) => Err(e),
        Err(_) => Ok(None),
    }
}

/// How the outputs are encoded: with the bottommost codec, on the caller's
/// thread, each cut at `table_bytes` of raw entries. `None`: raw.
fn output_encode(o: &Options, mode: WriteMode) -> Option<Encode> {
    (o.compression.codec_for(true) != Codec::None).then(|| Encode {
        dictionaries: mode == WriteMode::Dictionaries,
        min_value_bytes: o.compression.min_value_bytes as usize,
        target: TargetSize::Raw(o.table_bytes.max(1)),
        pool: None,
    })
}

/// The level the outputs go to: the shallowest level at least 1 whose
/// target (`level_base_bytes × level_multiplier^(level - 1)`) holds them,
/// so that the repaired store needs no compaction to settle; the deepest
/// level if none does.
fn output_level(o: &Options, metas: &[TableMeta]) -> usize {
    let total = metas.iter().fold(0u64, |acc, m| acc.saturating_add(m.size));
    (1..MAX_LEVELS)
        .find(|&l| compaction::level_target(o.level_base_bytes, o.level_multiplier, l) >= total)
        .unwrap_or(MAX_LEVELS - 1)
}

// ───────────────────────────── inputs ─────────────────────────────

/// One input table.
#[derive(Debug)]
struct Input {
    number: u64,
    /// Its file name in the store directory.
    name: String,
    level: Option<usize>,
    /// Its manifest record (the manifest path).
    meta: Option<TableMeta>,
    id: ObjectIdentity,
    seed: u64,
    /// Whole pages of the file.
    pages: u32,
    /// The footer, when it verified.
    footer: Option<Footer>,
    /// The file is missing or holds no page: nothing of it can be read.
    missing: bool,
    /// With no footer, its parsed key pages disagree on `FLAG_ILV`. Nothing is
    /// salvaged from it: its whole range (the manifest record's) is one lost
    /// range, and the file goes to `lost/` like any input.
    unsupported: bool,
    /// An ILV table (the footer's `ILV_TABLE`, or with no footer every parsed
    /// key page's `FLAG_ILV`).
    ilv: bool,
    /// The group region's end: the footer's `group_pages`, else found by
    /// walking the key pages ([`group_end_by_walk`]).
    group_end: u32,
    /// With no footer, the entries the manifest records when the walk met no
    /// page of a later region: the file may be cut inside the group region,
    /// and only this count tells ([`TableReader::next`]).
    open_end: Option<u64>,
    /// The large region: its first page and its pages (without the footer,
    /// everything from the group region's end to the last page).
    large_first: u32,
    large_pages: u32,
    /// `(C, O)` to parse key pages with: the footer's, else candidates.
    cutoffs: Vec<Cutoffs>,
    /// Pages a cursor reads at once: at least one group (a key page and
    /// its run, at most 1 + `MAX_RUN_PAGES`).
    window: u32,
    /// The table's point key range (footer, else manifest), the outer
    /// bounds of a lost range that reaches the table's first or last page.
    smallest: Option<Vec<u8>>,
    largest: Option<Vec<u8>>,
    /// The span of the range tombstones, reported when any were lost.
    rd_span: Option<KeyRange>,
    /// The largest seq the table holds (footer and salvaged fragments).
    max_seq: Seq,
    /// Canary `RepairTrustsIndex`: the index did not verify, and the
    /// planted salvage found no key page through it.
    index_lost: bool,
    rep: TableRepair,
}

/// What the merge reads.
#[derive(Debug, Default)]
struct Plan {
    inputs: Vec<Input>,
    /// The merge's table sources: each a list of inputs (by index) whose
    /// point ranges are sorted and disjoint, read one after another.
    cursors: Vec<Vec<usize>>,
    /// Every salvaged range tombstone (tables'; the WAL's are added).
    frags: Vec<SalvagedFrag>,
    left_out: Vec<LeftOutTable>,
}

/// The cutoffs to try on a key page whose table's footer did not read: the
/// options', then every other one a footer of the store records, then 512 and
/// 0: a store written under them, repaired under the current ones, may have no
/// footer left that says so. A page that parses under two of them reads the
/// same under both (the parser checks each value's place against the cutoffs,
/// which decide nothing else), so one more candidate never changes what
/// another reads.
fn cutoff_candidates(o: &Options, seen: &[Cutoffs]) -> Vec<Cutoffs> {
    let mut out = Vec::new();
    if let Ok(c) = Cutoffs::new(
        o.inline_value_max as usize,
        o.old_version_inline_max as usize,
    ) {
        out.push(c);
    }
    let legacy = Cutoffs::new(
        page::BuilderConfig::DEFAULT_INLINE_MAX,
        page::BuilderConfig::DEFAULT_OLD_INLINE_MAX,
    );
    for &c in seen.iter().chain(&legacy) {
        if !out.contains(&c) {
            out.push(c);
        }
    }
    out
}

fn footer_cutoffs(f: &Footer) -> Option<Cutoffs> {
    Cutoffs::new(usize::from(f.inline_max), usize::from(f.old_inline_max)).ok()
}

/// The manifest path: the version's tables, identity and level from the
/// manifest; one cursor per L0 table (newest first, as the version lists
/// them), one per deeper level.
fn plan_from_manifest(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    st: &VersionState,
    o: &Options,
    k: &'static Kernels,
) -> Result<Plan> {
    let mut plan = Plan::default();
    // One table file open at a time. A first pass reads each footer (the
    // cutoff candidates come from all of them); a second probes each table,
    // opening it again.
    let mut probes = Vec::new();
    for (level, metas) in st.levels.iter().enumerate() {
        let mut cursor = Vec::new();
        for m in metas {
            let id = identity_of(m);
            let name = table_name(m.number);
            let path = dir.join(&name);
            let footer = match open_table(fs, &path)? {
                Some((f, pages)) => match read_footer(&f, pages, Some(&id)) {
                    // An unreadable one is a damaged one here: the manifest
                    // lists the table, which is salvaged without it.
                    Err(Error::Io(e)) if is_spot(&e) => {
                        f.other_reads(&e).map_err(|e| in_file(e.into(), &path))?;
                        None
                    }
                    r => r.map_err(|e| in_file(e, &path))?.map(|(_, ft)| ft),
                },
                None => None,
            };
            probes.push((m.number, name, Some(level), Some(m.clone()), id, footer));
            if level == 0 {
                plan.cursors.push(vec![probes.len() - 1]);
            } else {
                cursor.push(probes.len() - 1);
            }
        }
        if !cursor.is_empty() {
            plan.cursors.push(cursor);
        }
    }
    let seen: Vec<Cutoffs> = probes
        .iter()
        .filter_map(|p| p.5.as_ref().and_then(footer_cutoffs))
        .collect();
    let cands = cutoff_candidates(o, &seen);
    for (number, name, level, meta, id, footer) in probes {
        let path = dir.join(&name);
        let f = open_table(fs, &path)?;
        let input = probe(
            number,
            name,
            level,
            meta,
            id,
            f,
            footer,
            &cands,
            k,
            &mut plan.frags,
        )
        .map_err(|e| in_file(e, &path))?;
        plan.inputs.push(input);
    }
    Ok(plan)
}

/// A table of the store directory whose footer verified under its own
/// identity (manifest-lost path).
struct Found {
    number: u64,
    name: String,
    id: ObjectIdentity,
    footer: Footer,
}

/// The tables of the store directory, by whether their identity read.
#[derive(Default)]
struct Footers {
    found: Vec<Found>,
    left_out: Vec<LeftOutTable>,
}

/// Reads the footer of every `*.gtb` in `top`. One table file open at a time
/// (see [`plan_from_manifest`]). A failed read fails the repair, which would
/// otherwise leave the table out as one without an identity.
fn read_footers(fs: &Arc<dyn Fs>, dir: &Path, top: &[String]) -> Result<Footers> {
    let mut out = Footers::default();
    for name in top {
        let Some(number) = db::parse_table_name(name) else {
            continue;
        };
        match own_footer(fs, &dir.join(name))? {
            Some((id, footer)) => out.found.push(Found {
                number,
                name: name.clone(),
                id,
                footer,
            }),
            None => out.left_out.push(LeftOutTable {
                name: name.clone(),
                reason: LeftOutReason::UnreadableIdentity,
                lost_name: None,
            }),
        }
    }
    Ok(out)
}

/// The footer of the table file at `path`, verified under the identity it
/// names itself; `None` when it does not verify.
fn own_footer(fs: &Arc<dyn Fs>, path: &Path) -> Result<Option<(ObjectIdentity, Footer)>> {
    match open_table(fs, path)? {
        Some((f, pages)) => read_footer(&f, pages, None).map_err(|e| in_file(e, path)),
        None => Ok(None),
    }
}

/// An I/O error with `path` in its text and its kind kept; any other error
/// as it is.
fn in_file(e: Error, path: &Path) -> Error {
    match e {
        Error::Io(e) => Error::Io(io::Error::new(e.kind(), format!("{}: {e}", path.display()))),
        e => e,
    }
}

/// Whose a WAL segment is, to the store with one key ([`whose_segment`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Whose {
    /// Its header verifies and names the key, or it holds a record under it.
    Own,
    /// Another store's ([`wal::is_another_stores`]); its key, if the header
    /// verifies as this segment's.
    Another(Option<StoreKey>),
    /// Its header does not verify, no record is under the key, and it is
    /// longer than a header. A segment takes its first record only once its
    /// header is synced, so this is damage and no tear, of any store's.
    Unknown,
    /// As `Unknown`, but no longer than a header: it holds nothing.
    Empty,
}

/// Whose segment `n`, stored at `path`, is, to the store with `key`. Reads it
/// whole, up to three times (the store's own healthy one once), one copy at a
/// time. Errors as [`wal::holds_record_keyed`]'s, with the file named.
fn whose_segment(fs: &Arc<dyn Fs>, path: &Path, n: u64, key: StoreKey) -> Result<Whose> {
    let judge = || {
        let names = wal::segment_key(fs, path, n)?.map(|(k, _)| k);
        if names == Some(key) || wal::holds_record_keyed(fs, path, n, key, &mut |_| {})? {
            return Ok(Whose::Own);
        }
        if names.is_some() || wal::is_another_stores(fs, path, n, key, &mut |_| {})? {
            return Ok(Whose::Another(names));
        }
        let longer = fs.open(path)?.len() > WAL_HEADER;
        Ok(if longer { Whose::Unknown } else { Whose::Empty })
    };
    judge().map_err(|e| in_file(e, path))
}

/// The files of one store in the directory.
#[derive(Debug, Default)]
struct Vote {
    files: u64,
    /// The tables among them.
    tables: u64,
    /// The first few files, for an error.
    names: Vec<String>,
}

/// The files by store key. The first half of a UUID stands for the key.
type Votes = BTreeMap<[u8; 8], Vote>;

impl Vote {
    fn count(&mut self, name: String) {
        self.files += 1;
        if self.names.len() < 4 {
            self.names.push(name);
        }
    }

    /// More files win, then more tables.
    fn weight(&self) -> (u64, u64) {
        (self.files, self.tables)
    }
}

/// The keys (in hex, as the number a segment's header holds) and their files.
fn show_votes<'a>(votes: impl Iterator<Item = (&'a [u8; 8], &'a Vote)>) -> String {
    let one = |(half, v): (&[u8; 8], &Vote)| {
        let more = v.files.saturating_sub(v.names.len() as u64);
        let more = match more {
            0 => String::new(),
            n => format!(" and {n} more"),
        };
        let key = u64::from_le_bytes(*half);
        format!("store key {key:016x} ({}{more})", v.names.join(", "))
    };
    votes.map(one).collect::<Vec<_>>().join(" and of ")
}

/// A segment's path in the store directory.
fn segment_name(path: &Path) -> String {
    let name = path.file_name().unwrap_or_default();
    format!("{}/{}", db::WAL_DIR, name.to_string_lossy())
}

/// For an error: `n` tables whose footers name no store.
fn show_footerless(n: usize) -> String {
    match n {
        1 => "1 table has a footer that cannot be read".to_owned(),
        n => format!("{n} tables have footers that cannot be read"),
    }
}

/// For a manifest `st` that reads, whose store has `key`: `InvalidArgument` if
/// no table and no segment is that store's while some are another's. The
/// manifest is then the stray file: the repaired store would be empty, and the
/// report say that nothing was lost. A segment with a record under `key` is
/// that store's whatever its header says, as in [`read_wal`]. Stops at the
/// first file that is the store's.
///
/// Damage may hide whose a file is. When it does so on one the manifest
/// needs (a table it lists, or a segment at or above its floor), a repair by
/// the manifest is not refused: it salvages the file, or reports it lost.
/// Nor does a file that fails to read fail it here. With `rebuild` (the
/// manifest-lost path), which cannot salvage a table without its footer, the
/// error says to repair without it first.
fn refuse_strays(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    top: &[String],
    wal_names: &[String],
    st: &VersionState,
    key: StoreKey,
    rebuild: bool,
) -> Result<()> {
    let listed: BTreeSet<u64> = st.levels.iter().flatten().map(|m| m.number).collect();
    let mut others = Votes::new();
    let mut footerless = 0;
    let mut undecided = false;
    for name in top {
        let Some(number) = db::parse_table_name(name) else {
            continue;
        };
        match own_footer(fs, &dir.join(name)) {
            Ok(Some((id, _))) => {
                let of = StoreKey::of(&id.store_uuid);
                if of == key {
                    return Ok(());
                }
                let v = others.entry(of.uuid_half()).or_default();
                v.tables += 1;
                v.count(name.clone());
            }
            Ok(None) | Err(_) => {
                footerless += 1;
                undecided |= listed.contains(&number);
            }
        }
    }
    for n in wal_names.iter().filter_map(|n| db::parse_log_name(n)) {
        let path = wal::segment_path(dir, n);
        match whose_segment(fs, &path, n, key) {
            Ok(Whose::Own) => return Ok(()),
            Ok(Whose::Another(Some(of))) => {
                let v = others.entry(of.uuid_half()).or_default();
                v.count(segment_name(&path));
            }
            Ok(Whose::Another(None) | Whose::Empty) => {}
            Ok(Whose::Unknown) => undecided |= n >= st.log_number,
            Err(Error::Io(e)) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) if rebuild => return Err(e),
            Err(_) => undecided |= n >= st.log_number,
        }
    }
    if others.is_empty() || (undecided && !rebuild) {
        return Ok(());
    }
    let unread = match footerless {
        0 => String::new(),
        n => format!(", and {}", show_footerless(n)),
    };
    let first = if undecided {
        "damaged files may be the manifest's own, so first repair without --rebuild-manifest, \
         which can salvage them; only if the manifest is the stray one, "
    } else {
        ""
    };
    Err(Error::InvalidArgument(format!(
        "repair: {}: the manifest is of store key {:016x}, but no table and no log segment is \
         known to be: there are files of {}{unread}: {first}move the files that do not belong \
         here (CURRENT and MANIFEST-*, or the others) to another directory and repair again",
        dir.display(),
        u64::from_le_bytes(key.uuid_half()),
        show_votes(others.iter()),
    )))
}

/// Whose store it is when no manifest reads. Its key is the one most files
/// carry, counting the tables and the segments that hold a record under the
/// key their header names; on a tie, the one with more tables. If no file
/// counts, the key most segment headers name: a segment whose only record is
/// damaged is still this store's. A tie that the tables do not decide either
/// is refused (`InvalidArgument`): the store's own files could go to `lost/`
/// as another's, and the repair say that nothing was lost.
///
/// The UUID is the one most of that key's tables carry (ties: the
/// smallest), with its most common shard. Without a table its first half is
/// the key, so that the old segments and the new ones share it, and the
/// second is new. Returned with whether a table or a record, and not only
/// a header, names it ([`LogKey::proven`]); `None` if nothing in the
/// directory names a store. Reads each segment whole, one at a time; a
/// failed read fails the repair, which could otherwise take the store's own
/// log for another's.
fn rebuilt_identity(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    wal_names: &[String],
    footers: &Footers,
) -> Result<Option<(Identity, bool)>> {
    let found = &footers.found;
    let half = |id: &ObjectIdentity| StoreKey::of(&id.store_uuid).uuid_half();
    let mut votes = Votes::new();
    let mut headers = Votes::new();
    for t in found {
        let v = votes.entry(half(&t.id)).or_default();
        v.tables += 1;
        v.count(t.name.clone());
    }
    for n in wal_names.iter().filter_map(|n| db::parse_log_name(n)) {
        let path = wal::segment_path(dir, n);
        match wal::segment_key(fs, &path, n) {
            Ok(Some((key, holds))) => {
                let name = segment_name(&path);
                if holds {
                    votes
                        .entry(key.uuid_half())
                        .or_default()
                        .count(name.clone());
                }
                headers.entry(key.uuid_half()).or_default().count(name);
            }
            Ok(None) => {}
            Err(Error::Io(e)) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(in_file(e, &path)),
        }
    }
    let proven = !votes.is_empty();
    let votes = if proven { &votes } else { &headers };
    let Some(most) = votes.values().map(Vote::weight).max() else {
        return Ok(None);
    };
    let mut first = votes.iter().filter(|(_, v)| v.weight() == most);
    let store = match (first.next(), first.next()) {
        (Some((store, _)), None) => *store,
        _ => {
            let unread = match footers.left_out.len() {
                0 => String::new(),
                n => format!(" ({}, so did not count)", show_footerless(n)),
            };
            return Err(Error::InvalidArgument(format!(
                "repair: {}: no manifest reads, and nothing says which store this is, as \
                 equally many files are of {}{unread}: move the files that do not belong here to \
                 another directory and repair again",
                dir.display(),
                show_votes(votes.iter().filter(|(_, v)| v.weight() == most)),
            )));
        }
    };
    let mut by_uuid: BTreeMap<[u8; 16], u64> = BTreeMap::new();
    for t in found.iter().filter(|t| half(&t.id) == store) {
        *by_uuid.entry(t.id.store_uuid).or_default() += 1;
    }
    let uuid = by_uuid
        .iter()
        .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
        .map(|(u, _)| *u);
    let Some(store_uuid) = uuid else {
        let mut id = Identity::generate(&**fs);
        id.store_uuid[..8].copy_from_slice(&store);
        return Ok(Some((id, proven)));
    };
    let mut shards: BTreeMap<u32, u64> = BTreeMap::new();
    for t in found.iter().filter(|t| t.id.store_uuid == store_uuid) {
        *shards.entry(t.id.origin_shard).or_default() += 1;
    }
    let origin_shard = shards
        .iter()
        .max_by(|a, b| a.1.cmp(b.1).then(b.0.cmp(a.0)))
        .map_or(0, |(s, _)| *s);
    let id = Identity {
        store_uuid,
        origin_shard,
        writer_epoch: 0,
    };
    Ok(Some((id, proven)))
}

/// The manifest-lost path: every `*.gtb` of the directory, identity from its
/// own footer (`footers`). The store is `identity` ([`rebuilt_identity`], or
/// the manifest's when one reads); a table of another is left out where it is,
/// and a table whose footer does not verify under its own identity is left out
/// and moved to `lost/`. Tables are sorted by smallest key and packed into
/// non-overlapping virtual levels, one cursor each.
fn plan_from_footers(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    footers: Footers,
    identity: &Identity,
    o: &Options,
    k: &'static Kernels,
) -> Result<Plan> {
    let Footers { found, left_out } = footers;
    let mut plan = Plan {
        left_out,
        ..Plan::default()
    };
    let seen: Vec<Cutoffs> = found
        .iter()
        .filter_map(|t| footer_cutoffs(&t.footer))
        .collect();
    let cands = cutoff_candidates(o, &seen);
    for t in found {
        let Found {
            number,
            name,
            id,
            footer,
        } = t;
        if id.store_uuid != identity.store_uuid {
            plan.left_out.push(LeftOutTable {
                name,
                reason: LeftOutReason::ForeignStore,
                lost_name: None,
            });
            continue;
        }
        let path = dir.join(&name);
        let f = open_table(fs, &path)?;
        let input = probe(
            number,
            name,
            None,
            None,
            id,
            f,
            Some(footer),
            &cands,
            k,
            &mut plan.frags,
        )
        .map_err(|e| in_file(e, &path))?;
        plan.inputs.push(input);
    }
    plan.left_out.sort_by(|a, b| a.name.cmp(&b.name));
    // Virtual levels: by smallest point key, each table into the first
    // level whose last table ends below it.
    let mut order: Vec<usize> = (0..plan.inputs.len())
        .filter(|&i| plan.inputs[i].smallest.is_some())
        .collect();
    order.sort_by(|&a, &b| {
        let (x, y) = (&plan.inputs[a], &plan.inputs[b]);
        x.smallest.cmp(&y.smallest).then(x.number.cmp(&y.number))
    });
    let mut levels: Vec<Vec<usize>> = Vec::new();
    for i in order {
        let lo = plan.inputs[i].smallest.clone();
        let slot = levels.iter().position(|l| {
            l.last()
                .is_some_and(|&j| plan.inputs[j].largest.as_ref() < lo.as_ref())
        });
        match slot {
            Some(s) => levels[s].push(i),
            None => levels.push(vec![i]),
        }
    }
    plan.cursors = levels;
    Ok(plan)
}

/// Whether `name` is a table being written ([`compaction::build_path`]).
fn is_build_name(name: &str) -> bool {
    name.strip_prefix("build-")
        .is_some_and(|t| db::parse_table_name(t).is_some())
}

fn table_name(number: u64) -> String {
    format!("{number:016x}.gtb")
}

/// Opens a table file: the file and its whole pages; `None` when it is
/// missing or holds no whole page.
fn open_table(fs: &Arc<dyn Fs>, path: &Path) -> Result<Option<(SpotFile, u32)>> {
    let f = match fs.open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(in_file(e.into(), path)),
    };
    let pages = u32::try_from(f.len() / PAGE_SIZE as u64).unwrap_or(u32::MAX);
    Ok((pages > 0).then(|| (SpotFile::new(f), pages)))
}

/// The footer of a table file of `pages` whole pages, verified under `id`
/// (the manifest's record), or under the identity it names itself; `None`
/// when it does not verify, and an error when it does not read, an unreadable
/// spot ([`is_spot`]) included.
fn read_footer(
    f: &SpotFile,
    pages: u32,
    id: Option<&ObjectIdentity>,
) -> Result<Option<(ObjectIdentity, Footer)>> {
    let Some(p) = pages.checked_sub(1) else {
        return Ok(None);
    };
    let mut last = [0u8; PAGE_SIZE];
    f.read_spot(u64::from(p) * PAGE_SIZE as u64, &mut last)?;
    let id = id
        .copied()
        .unwrap_or_else(|| table2::footer_identity(&last));
    let footer = table2::parse_footer(&last, pages, &id).ok();
    Ok(footer.map(|ft| (id, ft)))
}

fn read_page(f: &dyn ReadableFile, p: u32) -> Result<PageBuf> {
    let mut b = [0u8; PAGE_SIZE];
    f.read_exact_at(u64::from(p) * PAGE_SIZE as u64, &mut b)?;
    Ok(b)
}

/// Reads `n` pages from page `p` into fresh page buffers.
fn read_pages(f: &dyn ReadableFile, p: u32, n: u32) -> Result<Vec<PageBuf>> {
    let mut out = vec![[0u8; PAGE_SIZE]; n as usize];
    f.read_exact_at(u64::from(p) * PAGE_SIZE as u64, out.as_flattened_mut())?;
    Ok(out)
}

/// What [`repair`] learns of one table before the merge: its regions,
/// its range tombstones (salvaged up to the section's first bad page, into
/// `frags`; none if, without a footer, the section's start is not certain),
/// and, without a footer, where its group region ends. Reads the footer (done
/// by the caller), the section, and, only without a footer, the key pages'
/// headers.
#[allow(clippy::too_many_arguments)]
fn probe(
    number: u64,
    name: String,
    level: Option<usize>,
    meta: Option<TableMeta>,
    id: ObjectIdentity,
    file: Option<(SpotFile, u32)>,
    footer: Option<Footer>,
    cands: &[Cutoffs],
    k: &'static Kernels,
    frags: &mut Vec<SalvagedFrag>,
) -> Result<Input> {
    let seed = id.seed();
    let (meta_lo, meta_hi) = match &meta {
        // `None` when a range tombstone makes the table unbounded above.
        Some(m) => (Some(m.smallest.clone()), meta_span(m).upper),
        None => (None, None),
    };
    let mut input = Input {
        number,
        name,
        level,
        meta,
        id,
        seed,
        pages: 0,
        footer: None,
        missing: true,
        unsupported: false,
        ilv: false,
        group_end: 0,
        open_end: None,
        large_first: 0,
        large_pages: 0,
        cutoffs: Vec::new(),
        window: 1,
        smallest: meta_lo,
        largest: meta_hi,
        rd_span: None,
        max_seq: 0,
        index_lost: false,
        rep: TableRepair::empty(number, level),
    };
    let Some((f, pages)) = file else {
        // Nothing of it can be read: its whole range is lost, and its range
        // tombstones if the manifest says it had any.
        input.rep.lost_ranges.push(KeyRange {
            lower: input.smallest.clone(),
            upper: input.largest.clone(),
        });
        if let Some(m) = &input.meta {
            input.max_seq = m.max_seq;
            if let Some(rd) = &m.rd {
                input.rep.range_dels_lost = true;
                input.max_seq = input.max_seq.max(rd.max_seq);
                input.rd_span = Some(meta_span(m));
            }
        }
        return Ok(input);
    };
    input.missing = false;
    input.pages = pages;
    let last = pages - 1;
    // Index pages and the section: what a manifest record or footer says.
    let rd_expected = input.meta.as_ref().map(|m| m.rd.is_some());
    match footer {
        Some(ft) => {
            input.group_end = ft.group_pages.min(last);
            input.large_first = ft.large_first;
            input.large_pages = ft.large_pages;
            input.cutoffs = footer_cutoffs(&ft).into_iter().collect();
            input.max_seq = ft.max_seq;
            if ft.entries > 0 {
                input.smallest = Some(ft.smallest.clone());
                input.largest = Some(ft.largest.clone());
            }
            let runs = ft.group_pages.saturating_sub(ft.key_pages);
            input.window = window_pages(runs, ft.group_pages);
            // An ILV table's window also holds the 16 pages behind the
            // cursor's key page (its carried page).
            input.ilv = ft.ilv_map_pages > 0;
            if input.ilv {
                input.window = ilv_window(input.window);
            }
            if planted(Canary::RepairTrustsIndex) && ft.entries > 0 {
                // The planted bug: key pages found through the index (root
                // and level 0), which must verify for any to be found.
                let ok = (ft.index_first..ft.index_first.saturating_add(ft.index_pages)).all(|q| {
                    read_page(&f, q)
                        .is_ok_and(|b| table2::sealed_type(&b, seed, id.object_id, q, k).is_some())
                });
                input.index_lost = !ok;
            }
            if let Some(rd) = ft.rd {
                // An ILV table's get map lies between the section and the
                // index.
                let first = ft
                    .index_first
                    .checked_sub(ft.ilv_map_pages)
                    .and_then(|m| m.checked_sub(rd.pages));
                let section = match first {
                    Some(first) if first.checked_add(rd.pages).is_some_and(|e| e <= last) => {
                        let pages = read_pages(&f, first, rd.pages)?;
                        Some(table2::salvage_section(&ft, &pages, first, seed, k))
                    }
                    _ => None,
                };
                let (got, whole) = section.unwrap_or_default();
                if !whole {
                    input.rep.range_dels_lost = true;
                    input.rd_span = Some(match &input.meta {
                        Some(m) if m.rd.is_some() => meta_span(m),
                        _ => partial_span(&got, true),
                    });
                }
                input.max_seq = input.max_seq.max(rd.max_seq);
                frags.extend(got);
            }
            input.footer = Some(ft);
        }
        None => {
            // No footer (the manifest path only: its record gives the
            // identity). Every candidate `(C, O)`, the group region's end
            // found by walking, the large region up to the last page. In a
            // file cut short that page is no footer: it is read as the others.
            let cut = input
                .meta
                .as_ref()
                .is_some_and(|m| u64::from(pages) < m.size / PAGE_SIZE as u64);
            let last = if cut { pages } else { last };
            input.cutoffs = cands.to_vec();
            input.window = window_pages(MAX_RUN_PAGES as u32, last);
            let ctx = |c: Cutoffs, ilv: bool| TableContext {
                object_id: id.object_id,
                seed,
                cutoffs: c,
                group_pages: last,
                large_pages: last,
                ilv,
                codec: crate::page::CodecContext::NONE,
            };
            // No footer, so no `ILV_TABLE` to read: each key page is tried
            // with `FLAG_ILV` set and clear, and the parsed ones must agree.
            let ctxs: Vec<TableContext> = cands
                .iter()
                .flat_map(|&c| [ctx(c, false), ctx(c, true)])
                .collect();
            let walk = group_end_by_walk(&f, last, &ctxs, input.window, k)?;
            input.group_end = walk.end;
            if walk.open {
                input.open_end = input.meta.as_ref().map(|m| m.entries);
            }
            if walk.ilv && walk.runs {
                // They disagree: the whole table is one lost range, the
                // manifest record's, and nothing of it is read.
                input.unsupported = true;
                input.rep.lost_ranges.push(KeyRange {
                    lower: input.smallest.clone(),
                    upper: input.largest.clone(),
                });
            } else if walk.ilv {
                input.ilv = true;
                input.window = ilv_window(input.window);
            }
            input.large_first = input.group_end;
            input.large_pages = last - input.group_end;
            if let Some(m) = &input.meta {
                input.max_seq = m.max_seq.max(m.rd.as_ref().map_or(0, |r| r.max_seq));
            }
            // The section: the section pages that verify after the group
            // region, from the first, as long as they follow each other. A
            // page that is not one after the run (an index page, or a bad
            // section page) ends it; only a section page after that end is
            // a gap (the index pages that follow a whole section are not one).
            // A bad last section page shows as fewer fragments than the record
            // says.
            let mut first = None;
            let mut pages_rd: Vec<PageBuf> = Vec::new();
            let mut ended = false;
            let mut gap = false;
            for q in input.group_end..last {
                let b = read_page(&f, q)?;
                let is_rd = table2::sealed_as(&b, seed, id.object_id, q, PAGE_TYPE_RANGE_DEL, k);
                match (is_rd, first) {
                    (true, None) => {
                        first = Some(q);
                        pages_rd.push(b);
                    }
                    (true, Some(_)) if !ended => pages_rd.push(b),
                    (true, Some(_)) => gap = true,
                    (false, Some(_)) => ended = true,
                    (false, None) => {}
                }
            }
            // Only a section read from its first page is used: a later page may
            // start inside a record, whose bytes can decode as range tombstones
            // that never were and hide good keys of every table. The page is the
            // first when nothing lies before it, or a page of another type that
            // verifies (the filter's last, in a table with entries). That page
            // is read here: the walk may have passed it as a bad one.
            let starts = match first.map(|s| s.checked_sub(1)) {
                Some(Some(before)) => {
                    let b = read_page(&f, before)?;
                    table2::sealed_type(&b, seed, id.object_id, before, k)
                        .is_some_and(|t| t != PAGE_TYPE_RANGE_DEL)
                }
                _ => true,
            };
            let (got, whole) = match first {
                Some(s) if starts => {
                    table2::salvage_section_prefix(&pages_rd, s, seed, id.object_id, k)
                }
                Some(_) => (Vec::new(), false),
                None => (Vec::new(), true),
            };
            let want = input
                .meta
                .as_ref()
                .and_then(|m| m.rd.as_ref())
                .map(|r| r.fragments as usize);
            // Complete when the record says there are none and none was
            // found, or every page found verified and the fragments are as
            // many as the record says (a page lost after the last one
            // found is not seen otherwise).
            let complete = match want {
                Some(n) => whole && !gap && got.len() == n,
                None => first.is_none() && rd_expected != Some(true),
            };
            if !complete {
                input.rep.range_dels_lost = true;
                input.rd_span = Some(match &input.meta {
                    Some(m) if m.rd.is_some() => meta_span(m),
                    _ => partial_span(&got, true),
                });
            }
            input.max_seq = got.iter().map(|f| f.seq).fold(input.max_seq, Seq::max);
            frags.extend(got);
        }
    }
    Ok(input)
}

/// What a cursor reading `t` holds (step 3's budget): its window; on an
/// ILV table the `owned` buffer of a value crossing from its carried page (at
/// most 65,536 bytes: 16 pages; none on a table of one key page, and at most
/// its `run_value_bytes`); on a codec table whose footer read its decoder
/// ([`crate::compress::DECODER_CONTEXT_BYTES`]), its decoded value (at most
/// 65,536 bytes), its dictionaries and the buffer they are read into; on a
/// table whose footer did not read, the decoder and decoded value (its codec
/// is unknown and its slot-0 packed values are decoded; no dictionary is
/// read). A codec-0 runs table adds nothing.
fn cursor_bytes(t: &Input) -> u64 {
    let mut b = u64::from(t.window) * PAGE_SIZE as u64;
    if t.ilv && !planted(Canary::IlvRepairOwnedUncharged) {
        // A value crosses from a carried page only on a key page after the
        // table's first (a carried page lies before its key page), and is
        // at most the table's out-of-line bytes: a one-key-page table, or
        // one with no out-of-line value, never fills the buffer.
        let owned = match &t.footer {
            Some(f) if f.key_pages <= 1 => 0,
            Some(f) => f.run_value_bytes.min(crate::compress::MAX_RAW_LEN as u64),
            None => crate::compress::MAX_RAW_LEN as u64,
        };
        b += owned;
    }
    let decode = (crate::compress::DECODER_CONTEXT_BYTES + crate::compress::MAX_RAW_LEN) as u64;
    match &t.footer {
        Some(f) if f.codec.codec_mask != 0 => {
            let dicts: u64 = f.codec.dicts.iter().map(|d| u64::from(d.len)).sum();
            // The buffer `load_dicts` reads each dictionary into, whole pages
            // of the longest (at most 16 pages).
            let buf = f
                .codec
                .dicts
                .iter()
                .map(|d| u64::from(d.len).div_ceil(PAGE_SIZE as u64) * PAGE_SIZE as u64)
                .max()
                .unwrap_or(0);
            b += decode + dicts + buf;
        }
        Some(_) => {}
        // No footer: the codec is unknown, and a slot-0 packed value is
        // decoded (`TableReader::open`).
        None => b += decode,
    }
    b
}

/// The format bound on how far behind its key page an ILV range's carried page
/// lies (`ILV_BACK_MAX`).
const ILV_BACK: u32 = 16;

/// An ILV table's window: its runs window and the 16 pages behind the cursor's
/// key page.
fn ilv_window(runs_window: u32) -> u32 {
    if planted(Canary::IlvRepairNoBackWindow) {
        runs_window
    } else {
        runs_window.saturating_add(ILV_BACK)
    }
}

/// A cursor's window: one group at least (1 + its table's run pages, at
/// most `MAX_RUN_PAGES`), 16 pages at least for the read size, and no
/// more than the group region.
fn window_pages(runs: u32, group_pages: u32) -> u32 {
    let group = 1 + runs.min(MAX_RUN_PAGES as u32);
    group.max(16).min(group_pages.max(group))
}

/// The span a manifest record gives a table with range tombstones: its
/// extended bounds (`bound_flags` 2: unbounded above).
fn meta_span(m: &TableMeta) -> KeyRange {
    let upper = match &m.rd {
        Some(rd) if rd.bound_flags == 2 => None,
        _ => Some(m.largest.clone()),
    };
    KeyRange {
        lower: Some(m.smallest.clone()),
        upper,
    }
}

/// The span of a section salvaged in part, with no record of its bounds:
/// from its first fragment's start when the section's start was read
/// (`first_read`), unbounded above (what was lost may reach anywhere).
fn partial_span(got: &[SalvagedFrag], first_read: bool) -> KeyRange {
    KeyRange {
        lower: if first_read {
            got.first().map(|f| f.start.clone())
        } else {
            None
        },
        upper: None,
    }
}

/// Without a footer: where the group region ends. Walks from page 0 as the
/// cursor will (a key page that verifies: on past its run; a page that
/// does not: the next page), and stops at the first page that is a sealed
/// page of another type (a large directory, filter, section or index
/// page): the regions after the group region.
///
/// With no large region the dictionary region (unsealed pages) lies between
/// the last group and that page. The pages after the last key page that parsed
/// are taken as the dictionary region, and the group region ends before them,
/// only when they tile exactly into dictionaries (`dictionary_region`) whose
/// ids' low 32 bits are the `aux` of the walk's codec-4 key pages; otherwise
/// they stay in the group region (damaged group pages: their keys a lost
/// range).
fn group_end_by_walk(
    f: &dyn ReadableFile,
    last: u32,
    ctxs: &[TableContext],
    window: u32,
    k: &'static Kernels,
) -> Result<GroupWalk> {
    let mut w = Window::new(window);
    let mut p = 0u32;
    let mut out = GroupWalk {
        end: 0,
        open: false,
        ilv: false,
        runs: false,
    };
    // One past the last parsed group, and the `aux` (a dictionary id's low 32
    // bits) of each codec-4 key page with a dictionary slot.
    let mut parsed_end = 0u32;
    let mut auxes: Vec<u32> = Vec::new();
    while p < last {
        w.ensure(f, p, 1, last)?;
        let Some(b) = w.page(p) else {
            return Err(Error::corruption("repair: a page not read"));
        };
        // No footer, so each page's own codec fields stand in for its codec
        // context ([`page_codec`]).
        let codec = page_codec(b);
        if let Some((run, ilv)) = ctxs.iter().find_map(|c| {
            let c = TableContext { codec, ..*c };
            KeyPageView::parse_with_kernels(b, p, &c, k)
                .ok()
                .map(|v| (v.run_pages(), c.ilv))
        }) {
            if ilv {
                out.ilv = true;
            } else {
                out.runs = true;
            }
            if codec.dict_count > 0 && auxes.len() < crate::page::MAX_DICTS {
                let aux = u32::from_le_bytes([b[0x28], b[0x29], b[0x2A], b[0x2B]]);
                if !auxes.contains(&aux) {
                    auxes.push(aux);
                }
            }
            p = p.saturating_add(1 + run);
            parsed_end = p.min(last);
            continue;
        }
        let seed = ctxs.first().map_or(0, |c| c.seed);
        let obj = ctxs.first().map_or(0, |c| c.object_id);
        if table2::sealed_type(b, seed, obj, p, k).is_some_and(|t| t != PAGE_TYPE_DATA) {
            out.end = dictionary_start(f, parsed_end, p, &auxes)?;
            return Ok(out);
        }
        p += 1;
    }
    out.end = dictionary_start(f, parsed_end, p.min(last), &auxes)?;
    out.open = true;
    Ok(out)
}

/// Where the group region found by the walk ends: `from` when pages `from..to`
/// (after the last parsed group) are exactly a dictionary region, else `to`. A
/// dictionary region is at most 128 pages, tiled from its first page by
/// dictionaries of at most 16 pages, each its bytes then zeros to its last
/// page's end, and XXH3-64 of its bytes (`SEED_FILE`) is its id, whose low 32
/// bits a key page names in `aux`. A dictionary's length is taken as ending at
/// its last non-zero byte (one that ends in zero bytes is not recognised, and
/// its region stays in the group region). Reads one dictionary's pages at a
/// time (at most 64 KiB).
fn dictionary_start(f: &dyn ReadableFile, from: u32, to: u32, auxes: &[u32]) -> Result<u32> {
    const MAX_REGION: u32 = 128;
    const MAX_DICT: u32 = 16;
    if auxes.is_empty() || from >= to || to - from > MAX_REGION {
        return Ok(to);
    }
    let mut buf: Vec<u8> = Vec::new();
    let mut q = from;
    'tiles: while q < to {
        buf.clear();
        for m in 1..=MAX_DICT.min(to - q) {
            let at = buf.len();
            buf.resize(at + PAGE_SIZE, 0);
            f.read_exact_at(u64::from(q + m - 1) * PAGE_SIZE as u64, &mut buf[at..])?;
            let Some(nz) = buf[at..].iter().rposition(|&x| x != 0) else {
                continue;
            };
            let len = at + nz + 1;
            let id = crate::coding::xxh3(&buf[..len], crate::coding::SEED_FILE);
            if auxes.contains(&(id as u32)) {
                q += m;
                continue 'tiles;
            }
        }
        return Ok(to);
    }
    Ok(from)
}

/// What [`group_end_by_walk`] found: where the group region ends, whether
/// no page of a later region was met (`open`), and whether key pages with
/// `FLAG_ILV` and without it parsed.
struct GroupWalk {
    end: u32,
    open: bool,
    ilv: bool,
    runs: bool,
}

// ───────────────────────────── the WAL ─────────────────────────────

/// Where the WAL is read from.
#[derive(Debug, Clone, Copy)]
enum WalFloor {
    /// The manifest's `log_number`: every record, as open replays them.
    Manifest(u64),
    /// The lowest segment that starts a chain (the manifest lost): only
    /// ops above every table's seq (older ones are in a table already, or
    /// were dropped by a compaction).
    Lowest(Seq),
}

/// The WAL's ops in key order, in one arena.
#[derive(Debug, Default)]
struct WalOps {
    arena: Vec<u8>,
    ops: Vec<WalOp>,
}

#[derive(Debug, Clone, Copy)]
struct WalOp {
    at: usize,
    key_len: usize,
    value_len: usize,
    seq: Seq,
    kind: Kind,
}

impl WalOps {
    fn key(&self, o: &WalOp) -> &[u8] {
        &self.arena[o.at..o.at + o.key_len]
    }

    fn value(&self, o: &WalOp) -> &[u8] {
        let v = o.at + o.key_len;
        &self.arena[v..v + o.value_len]
    }
}

/// What [`read_wal`] read.
#[derive(Debug, Default)]
struct WalRead {
    ops: WalOps,
    /// The WAL's range deletes.
    frags: Vec<SalvagedFrag>,
    records: u64,
    bytes_lost: u64,
    /// The largest seq recovered (open's `ChainEnd::max_seq`).
    max_seq: Seq,
    /// The chain's tail: its number, where its records end, the seq after
    /// them.
    tail: Option<(u64, u64, Seq)>,
    /// The old chain's last segment and the `prev_end` the new floor segment
    /// names when it is not the sealed tail's successor: where the tail's
    /// records end; or, when the chain stops before its tail, one byte past
    /// the tail's length or, when open's walk would cross the link
    /// ([`WalRead::compat`]), where the tail's records end. `None` when no
    /// chain reads. See [`repair`]'s floor segment.
    link: Option<(u64, u64)>,
    /// When the chain stops before its tail `T` but the live manifest's floor
    /// lies above the stop (a `rebuild_manifest` repair of a store whose
    /// damage is in an obsolete segment), open's walk of the old store reaches
    /// `T`, so the link names where `T`'s records end, and this is the seq
    /// after them: the new floor segment's `first_seq` when it is above
    /// `last_seq + 1`, so that open crosses the link exactly as it reads `T`
    /// as its tail. The new segment is then marked in `lost/`
    /// ([`floor_marker_name`]) so that the manifest-lost path never merges a
    /// record across the link.
    compat: Option<Seq>,
    /// Segments in `wal/`.
    segments: u64,
    /// The segments whose bytes count in `bytes_lost` (copied into `lost/`
    /// before the commit), ascending.
    lost_segs: Vec<u64>,
    /// The segments whose header is bad but which hold a record and which will
    /// not be on the new chain, so that `Db::open` with `paranoid_checks`
    /// would refuse the repaired store while one is in `wal/`. Moved (not
    /// copied) into `lost/` before the commit, as open sets them aside.
    /// Ascending. See [`set_aside`].
    set_aside: Vec<u64>,
    /// The largest number of a segment in `lost/` that a repair which never
    /// committed set aside, counted again in `bytes_lost` (see
    /// [`lost_still_lost`]).
    lost_aside_max: Option<u64>,
    /// The segments in `wal/` that are another store's
    /// ([`wal::is_another_stores`]): no record of theirs is read, and none of
    /// their bytes counts as lost.
    others: BTreeSet<u64>,
    /// The segments from the floor up that may be any store's
    /// ([`Whose::Unknown`]), so lost: each is in `lost_segs`, its bytes in
    /// `bytes_lost`.
    unknown: BTreeSet<u64>,
}

impl WalRead {
    /// Counts the `unknown` segments, those not counted yet, as lost.
    fn lose_unknown(&mut self, seg_len: impl Fn(u64) -> Result<u64>) -> Result<()> {
        for &n in &self.unknown {
            if !self.lost_segs.contains(&n) {
                self.bytes_lost = self.bytes_lost.saturating_add(seg_len(n)?);
                self.lost_segs.push(n);
            }
        }
        Ok(())
    }
}

/// The key the log is read and written with.
#[derive(Debug, Clone, Copy)]
struct LogKey {
    key: StoreKey,
    /// The manifest, a table or a segment's header names it. If not, it is
    /// a new store's, and no segment is another's by it.
    named: bool,
    /// The manifest, a table or a record under it says it is this store's.
    /// If not, a segment without a header that verifies may be of any key,
    /// and its records cannot be judged: one longer than its header counts
    /// as holding one (as in open without `CURRENT`).
    proven: bool,
}

/// Bytes of a record's frame around its body: its header and its link.
const WAL_RECORD_FRAME: u64 = 32 + 8;
/// A WAL segment's header.
const WAL_HEADER: u64 = 64;

/// The name in `lost/` of the marker a repair writes, before its commit, for
/// its new floor segment `w` when `w`'s link to the old chain is one open
/// crosses ([`WalRead::compat`]). Only repair reads it: on the manifest-lost
/// path a replay never merges a record across a link into a marked segment. It
/// does not parse as a table, a manifest or a WAL segment, so open, verify and
/// [`lost_still_lost`] pass over it.
fn floor_marker_name(w: u64) -> String {
    format!("{w:016x}{FLOOR_MARKER_SUFFIX}")
}

const FLOOR_MARKER_SUFFIX: &str = ".repair-floor";

/// Removes the floor marker of `w` written by a repair that is failing before
/// its commit, and syncs `lost/` after it. Best effort: any failure (the
/// marker never made, a removal or a sync failing) leaves it, which is
/// harmless while a live manifest reads.
fn remove_floor_marker(fs: &dyn Fs, dir: &Path, w: u64) {
    let lost_dir = dir.join(db::LOST_DIR);
    if fs.remove(&lost_dir.join(floor_marker_name(w))).is_ok() {
        let _ = fs.sync_dir(&lost_dir);
    }
}

/// The segment number a [`floor_marker_name`] names, exactly as written.
fn parse_floor_marker(name: &str) -> Option<u64> {
    db::parse_suffixed(name, FLOOR_MARKER_SUFFIX)
}

/// Segment `t` read as open reads a chain's tail: where its records end and
/// the seq after them. `None` when `t` is not the newest segment with a valid
/// header, or no longer reads as one. Reads `t` whole, uncharged, as the other
/// reads of one segment here.
fn tail_end(fs: &Arc<dyn Fs>, dir: &Path, log: LogKey, t: u64) -> Result<Option<(u64, Seq)>> {
    let mut c = match wal::find_chain_keyed(fs, dir, t, log.key, &mut |_| {}) {
        Ok(c) => c,
        Err(Error::Corruption(_) | Error::InvalidArgument(_)) => return Ok(None),
        Err(e) => return Err(e),
    };
    if c.chain != [t] {
        return Ok(None);
    }
    match c.replay(|_| Ok(())) {
        Ok(end) => Ok(end
            .tail
            .filter(|&(n, _)| n == t)
            .map(|(_, e)| (e, end.max_seq.saturating_add(1)))),
        Err(Error::Corruption(_)) => Ok(None),
        Err(e) => Err(e),
    }
}

/// What one replay of a chain read ([`replay_attempt`]).
#[derive(Debug, Default)]
struct Attempt {
    /// The ops above the floor's seq, in log order.
    ops: WalOps,
    frags: Vec<SalvagedFrag>,
    /// Records holding an op above the floor's seq.
    records: u64,
    /// The bytes of those records, and the places on the chain of the segments
    /// holding them (what a boundary stop loses).
    above_bytes: u64,
    above_segs: Vec<usize>,
    /// The segment the replay is in (by its place on the chain), its
    /// length, and the offset where its last good record ends.
    at_seg: Option<usize>,
    seg_bytes: u64,
    off: u64,
    /// The replay was stopped at a link into a marked floor segment
    /// ([`floor_marker_name`]).
    marker_stop: bool,
}

/// Replays `chain`, gathering every op above `above`. A link into a segment
/// of `marked` stops it (`Corruption`, [`Attempt::marker_stop`]). The outer
/// `Err` is a record body that does not decode.
fn replay_attempt(
    chain: &mut wal::Chain,
    above: Seq,
    marked: &[u64],
) -> Result<(Result<wal::ChainEnd>, Attempt)> {
    let mut a = Attempt {
        off: WAL_HEADER,
        ..Attempt::default()
    };
    let mut own_error: Option<Error> = None;
    let res = chain.replay(|ev| {
        match ev {
            ReplayEvent::Held(n) if n > 0 => {
                a.at_seg = Some(a.at_seg.map_or(0, |i| i + 1));
                a.seg_bytes = n;
                a.off = WAL_HEADER;
            }
            ReplayEvent::SegmentEnd { next, .. } if marked.contains(&next) => {
                a.marker_stop = true;
                return Err(Error::corruption(format!(
                    "repair: WAL segment {next} is a repair's floor segment"
                )));
            }
            ReplayEvent::Held(_) | ReplayEvent::SegmentEnd { .. } => {}
            ReplayEvent::Record(seq, body) => {
                let frame = WAL_RECORD_FRAME + body.len() as u64;
                a.off = a.off.saturating_add(frame);
                let mut merged = false;
                let iter = match BatchIter::new(body) {
                    Ok(it) => it,
                    Err(e) => {
                        own_error = Some(e);
                        return Err(Error::corruption("repair: a WAL body"));
                    }
                };
                for (i, op) in iter.enumerate() {
                    let op = match op {
                        Ok(op) => op,
                        Err(e) => {
                            own_error = Some(e);
                            return Err(Error::corruption("repair: a WAL body"));
                        }
                    };
                    let s = seq + i as u64;
                    if s <= above {
                        continue;
                    }
                    merged = true;
                    match op {
                        BatchOp::Point { kind, key, value } => {
                            let at = a.ops.arena.len();
                            a.ops.arena.extend_from_slice(key);
                            a.ops.arena.extend_from_slice(value);
                            a.ops.ops.push(WalOp {
                                at,
                                key_len: key.len(),
                                value_len: value.len(),
                                seq: s,
                                kind,
                            });
                        }
                        BatchOp::Range { start, end } => a.frags.push(SalvagedFrag {
                            start: start.to_vec(),
                            end: end.map(<[u8]>::to_vec),
                            seq: s,
                        }),
                    }
                }
                if merged {
                    a.records += 1;
                    a.above_bytes = a.above_bytes.saturating_add(frame);
                    let i = a.at_seg.unwrap_or(0);
                    if a.above_segs.last() != Some(&i) {
                        a.above_segs.push(i);
                    }
                }
            }
        }
        Ok(())
    });
    if let Some(e) = own_error {
        return Err(e);
    }
    Ok((res, a))
}

/// Reads the WAL from `floor` as recovery does: records up to the first bad
/// one; the rest of the chain from there is counted as bytes lost.
/// `live_floor` is the floor of the live manifest when one reads (on the
/// manifest-lost path too, when `rebuild_manifest` forced it): where open
/// would walk the old store from.
fn read_wal(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    log: LogKey,
    wal_names: &[String],
    lost_names: &[String],
    floor: WalFloor,
    live_floor: Option<u64>,
) -> Result<WalRead> {
    let mut segs: Vec<u64> = wal_names
        .iter()
        .filter_map(|n| db::parse_log_name(n))
        .collect();
    segs.sort_unstable();
    let mut out = WalRead {
        segments: segs.len() as u64,
        ..WalRead::default()
    };
    // Below the manifest's floor every record is in the tables already.
    let from = match floor {
        WalFloor::Manifest(f) => f,
        WalFloor::Lowest(_) => 0,
    };
    if log.named {
        for &n in &segs {
            // One that does not read is moved like every old segment; what
            // the salvage needs of it, it reads itself.
            match whose_segment(fs, &wal::segment_path(dir, n), n, log.key) {
                Ok(Whose::Another(_)) => {
                    out.others.insert(n);
                }
                Ok(Whose::Unknown) if n >= from => {
                    out.unknown.insert(n);
                }
                _ => {}
            }
        }
    }
    let seg_len = |n: u64| -> Result<u64> {
        let path = wal::segment_path(dir, n);
        match fs.open(&path) {
            Ok(f) => Ok(f.len()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(0),
            Err(e) => Err(in_file(e.into(), &path)),
        }
    };
    // The chain is found and replayed over many segments: its I/O errors
    // name `wal/`.
    let in_wal = |e: Error| in_file(e, &dir.join(db::WAL_DIR));
    let (floors, above): (Vec<u64>, Seq) = match floor {
        WalFloor::Manifest(f) => (vec![f], 0),
        WalFloor::Lowest(s) => (segs.clone(), s),
    };
    let mut chain = None;
    for &f in &floors {
        match wal::find_chain_keyed(fs, dir, f, log.key, &mut |_| {}) {
            Ok(c) if c.tail().is_some() => {
                chain = Some(c);
                break;
            }
            Ok(_) => {}
            Err(Error::Corruption(_) | Error::InvalidArgument(_)) => {}
            Err(e) => return Err(in_wal(e)),
        }
    }
    let Some(mut chain) = chain else {
        // No chain reads: every segment at or above the floor is lost
        // (nothing at all when there is none).
        // One that holds no record (the header-only floor segment a failed
        // repair created) loses nothing.
        for &n in segs.iter().filter(|&&n| n >= from) {
            if may_hold_record(fs, &wal::segment_path(dir, n), n, log) {
                out.bytes_lost = out.bytes_lost.saturating_add(seg_len(n)?);
                out.lost_segs.push(n);
            }
        }
        out.lose_unknown(seg_len)?;
        out.set_aside = set_aside(fs, dir, log, &segs, &[], &out.lost_segs, from)?;
        let (bytes, max) = lost_still_lost(fs, dir, log, &segs, lost_names, floor);
        out.bytes_lost = out.bytes_lost.saturating_add(bytes);
        out.lost_aside_max = max;
        return Ok(out);
    };
    let first_chain = chain.chain.clone();
    // On the manifest-lost path a chain found from a floor above the lowest
    // segment leaves the segments below it off the chain: one that holds a
    // record (its header damaged, or its link to the chain broken) is counted
    // lost. Its records' seqs cannot be checked against the tables' without a
    // chain, so it counts whole.
    let mut below_lost: Vec<u64> = Vec::new();
    if matches!(floor, WalFloor::Lowest(_))
        && let Some(&first) = first_chain.first()
    {
        for &n in segs.iter().filter(|&&n| n < first) {
            if wal_holds_record(fs, dir, n, log)? {
                below_lost.push(n);
            }
        }
    }
    // Segments newer than the tail whose header is bad although a record in
    // them proves them synced. Their records are not salvaged: every byte of
    // them is lost.
    let damaged = chain.damaged.clone();
    // The floor segments of repairs that made a link open crosses; on the
    // manifest-lost path a replay never merges across one (see the notes at
    // the top). A marker for `w` above a live manifest's floor is ignored. A
    // committed repair leaves the floor at `w` or above (floors only rise, and
    // a later repair's floor lies above every marked number), so that repair
    // never committed and the link into `w` is one the live store still uses.
    // With no manifest that reads, every marker counts.
    let marked: Vec<u64> = match floor {
        WalFloor::Lowest(_) => lost_names
            .iter()
            .filter_map(|n| parse_floor_marker(n))
            .filter(|&w| live_floor.is_none_or(|f| w <= f))
            .collect(),
        WalFloor::Manifest(_) => Vec::new(),
    };
    // On the manifest-lost path a replay that stops at a boundary loses the
    // records it read (the replay-boundary rule) and is retried with the
    // segment after the boundary as its floor, so that the records on the
    // segments after the boundary are kept. Each retry's floor lies above the
    // last one's, so this ends.
    let mut lost = 0u64;
    let (numbers, cur, res, att) = loop {
        let numbers = chain.chain.clone();
        let (res, att) = replay_attempt(&mut chain, above, &marked)?;
        let cur = att.at_seg.unwrap_or(0);
        let boundary = matches!(floor, WalFloor::Lowest(_))
            && matches!(res, Err(Error::Corruption(_)))
            && (att.marker_stop || chain.replay_stop() == Some(wal::ReplayStop::Boundary));
        if !boundary {
            break (numbers, cur, res, att);
        }
        // The rest of the segment it stopped in, and every record it read with
        // an op above the tables' max seq (none merged); the segments holding
        // them are copied into lost/ before the commit.
        let rest = att.seg_bytes.saturating_sub(att.off);
        if rest > 0
            && let Some(&n) = numbers.get(cur)
        {
            out.lost_segs.push(n);
        }
        lost = lost.saturating_add(rest).saturating_add(att.above_bytes);
        out.lost_segs
            .extend(att.above_segs.iter().filter_map(|&i| numbers.get(i)));
        // The segment after the boundary. With no segment held yet, the
        // header of the chain's first segment changed (a boundary too):
        // that segment counts whole and the next one is the floor.
        let next_i = match att.at_seg {
            Some(i) => i + 1,
            None => {
                if let Some(&n) = numbers.first()
                    && may_hold_record(fs, &wal::segment_path(dir, n), n, log)
                {
                    lost = lost.saturating_add(seg_len(n)?);
                    out.lost_segs.push(n);
                }
                1
            }
        };
        let retry = match numbers.get(next_i) {
            Some(&next) => match wal::find_chain_keyed(fs, dir, next, log.key, &mut |_| {}) {
                Ok(c) if c.tail().is_some() && c.chain.first() == Some(&next) => Some(c),
                Ok(_) | Err(Error::Corruption(_) | Error::InvalidArgument(_)) => None,
                Err(e) => return Err(in_wal(e)),
            },
            None => None,
        };
        match retry {
            Some(c) => chain = c,
            None => {
                // No chain reads from there (the directory changed): every
                // later segment of this chain counts as for a stop, none
                // of this attempt's records is merged.
                let mut att = att;
                att.ops = WalOps::default();
                att.frags.clear();
                att.records = 0;
                att.seg_bytes = 0;
                att.off = WAL_HEADER;
                let cur = next_i.saturating_sub(1);
                break (
                    numbers,
                    cur,
                    Err(Error::corruption("repair: a WAL retry")),
                    att,
                );
            }
        }
    };
    out.ops = att.ops;
    out.frags = att.frags;
    out.records = att.records;
    match res {
        Ok(end) => {
            out.max_seq = end.max_seq;
            if let Some((t, e)) = end.tail {
                let tail_lost = att.seg_bytes.saturating_sub(e);
                lost = lost.saturating_add(tail_lost);
                if tail_lost > 0 {
                    out.lost_segs.push(t);
                }
                out.tail = Some((t, e, end.max_seq.saturating_add(1)));
                out.link = Some((t, e));
            }
        }
        Err(Error::Corruption(_)) => {
            // A segment before the tail stopped short: the rest of it and
            // every later segment of the chain.
            let rest = att.seg_bytes.saturating_sub(att.off);
            if rest > 0
                && let Some(&n) = numbers.get(cur)
            {
                out.lost_segs.push(n);
            }
            lost = lost.saturating_add(rest);
            for &n in numbers.iter().skip(cur + 1) {
                // One with no record loses nothing.
                if may_hold_record(fs, &wal::segment_path(dir, n), n, log) {
                    lost = lost.saturating_add(seg_len(n)?);
                    out.lost_segs.push(n);
                }
            }
            // The new floor segment links to the chain's tail. Its `prev_end`
            // lies one byte past the tail's end, so that no replay can ever
            // cross this link (a boundary stop, whatever the seqs). Unless
            // open's walk of the old store crosses it (the live manifest's
            // floor lies above the stop): then the link is the one a rollover
            // would have made, and a marker keeps the manifest-lost path from
            // crossing it.
            if let Some(&t) = numbers.last() {
                let stop = numbers.get(cur).copied().unwrap_or(t);
                let compat = match live_floor {
                    Some(f) if f > stop => tail_end(fs, dir, log, t)?,
                    _ => None,
                };
                out.link = Some(match compat {
                    Some((e, next)) => {
                        out.compat = Some(next);
                        (t, e)
                    }
                    None => (t, seg_len(t)?.max(WAL_HEADER).saturating_add(1)),
                });
            }
            out.max_seq = out
                .ops
                .ops
                .iter()
                .map(|o| o.seq)
                .chain(out.frags.iter().map(|f| f.seq))
                .max()
                .unwrap_or(0);
        }
        Err(e) => return Err(in_wal(e)),
    }
    out.bytes_lost = lost;
    for n in damaged {
        out.bytes_lost = out.bytes_lost.saturating_add(seg_len(n)?);
        out.lost_segs.push(n);
    }
    for n in below_lost {
        out.bytes_lost = out.bytes_lost.saturating_add(seg_len(n)?);
        out.lost_segs.push(n);
    }
    out.lose_unknown(seg_len)?;
    out.lost_segs.sort_unstable();
    out.lost_segs.dedup();
    // Every retry's chain is a part of the first one, with the same tail.
    let tail = numbers.last().copied().unwrap_or(0);
    out.set_aside = set_aside(fs, dir, log, &segs, &first_chain, &out.lost_segs, tail)?;
    let (bytes, max) = lost_still_lost(fs, dir, log, &segs, lost_names, floor);
    out.bytes_lost = out.bytes_lost.saturating_add(bytes);
    out.lost_aside_max = max;
    // Key order: key ascending, seq descending (the arena stays in log
    // order; only the op records move).
    let WalOps { arena, ops } = &mut out.ops;
    ops.sort_unstable_by(|a, b| {
        arena[a.at..a.at + a.key_len]
            .cmp(&arena[b.at..b.at + b.key_len])
            .then(b.seq.cmp(&a.seq))
    });
    Ok(out)
}

/// Whether segment `n`, stored at `path`, holds a record of the store
/// (`wal::holds_record_keyed`), or, when the key is not proven, may
/// ([`LogKey::proven`]).
fn holds_record(fs: &Arc<dyn Fs>, path: &Path, n: u64, log: LogKey) -> Result<bool> {
    let holds = || {
        if log.proven {
            return wal::holds_record_keyed(fs, path, n, log.key, &mut |_| {});
        }
        let longer = fs.open(path)?.len() > WAL_HEADER;
        Ok(longer && !(log.named && wal::is_another_stores(fs, path, n, log.key, &mut |_| {})?))
    };
    holds().map_err(|e| in_file(e, path))
}

/// Whether segment `n` holds a record ([`holds_record`]); a segment gone,
/// or with a WAL version 1 header, holds none here.
fn wal_holds_record(fs: &Arc<dyn Fs>, dir: &Path, n: u64, log: LogKey) -> Result<bool> {
    match holds_record(fs, &wal::segment_path(dir, n), n, log) {
        Ok(b) => Ok(b),
        Err(Error::InvalidArgument(_)) => Ok(false),
        Err(Error::Io(e)) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

/// Whether WAL segment `n`, stored at `path`, may hold a record, so that its
/// bytes count as lost. Only a segment read whole and found to hold none (a
/// header-only one) loses nothing; one gone holds none. Any other outcome
/// counts it, conservatively: a read error (it cannot be shown empty, and
/// counting does not fail the repair) or a WAL version 1 header. Reads the
/// whole segment, uncharged (as the check below the chain does), one at a
/// time.
fn may_hold_record(fs: &Arc<dyn Fs>, path: &Path, n: u64, log: LogKey) -> bool {
    match holds_record(fs, path, n, log) {
        Ok(b) => b,
        Err(Error::Io(e)) if e.kind() == io::ErrorKind::NotFound => false,
        Err(_) => true,
    }
}

/// The segment number of a WAL name in `lost/`: `{n:016x}.log`, or that
/// with the `.{k}` suffix (decimal digits) a move or copy added to avoid an
/// existing name.
fn lost_log_number(name: &str) -> Option<u64> {
    if let Some(n) = db::parse_log_name(name) {
        return Some(n);
    }
    let (stem, k) = name.rsplit_once('.')?;
    if k.is_empty() || !k.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    db::parse_log_name(stem)
}

/// The WAL bytes in `lost/` (`lost_names`) that a repair which never committed
/// set aside or trimmed away, still lost: their bytes, to add to `bytes_lost`,
/// and the largest number of a segment counted whole. `lost/` is the durable
/// record of such a change to `wal/`, so a rerun counts the bytes as the first
/// run did and does not move them again.
///
/// Only segments numbered at or above the manifest's WAL floor count, or,
/// on the manifest-lost path, any; after a commit the new floor lies above
/// every old segment, so nothing is counted twice. Of several files in
/// `lost/` of one number, the longest is the copy. Then, by whether the
/// number is still in `wal/` (`segs`):
///
/// - **Not in `wal/`:** the copy counts whole, if it may hold a record
///   ([`may_hold_record`]). A segment open set aside that meets the floor rule
///   counts too: an over-report, conservative.
/// - **In `wal/` (M3's copy):** the copy counts by how much it is longer than
///   `wal/n`: the bytes the seal before the commit trimmed away, which the
///   rerun's own read of `wal/n` no longer sees. A copy that was not trimmed
///   has a difference of 0, so the bytes the rerun counts from `wal/n` itself
///   are not counted twice. The difference counts as the first run's count of
///   the tail did, without a record check. A `wal/n` that cannot be opened for
///   its length counts as 0 B long (conservative). A file in `lost/` that is
///   another store's segment of that number is no copy of `wal/n`.
///
/// Reads each whole-count candidate whole, uncharged, one at a time.
fn lost_still_lost(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    log: LogKey,
    segs: &[u64],
    lost_names: &[String],
    floor: WalFloor,
) -> (u64, Option<u64>) {
    let lost_dir = dir.join(db::LOST_DIR);
    // Segments not in wal/: the longest copy that may hold a record.
    let mut whole: BTreeMap<u64, u64> = BTreeMap::new();
    // Segments still in wal/: the longest copy.
    let mut copies: BTreeMap<u64, u64> = BTreeMap::new();
    for name in lost_names {
        let Some(n) = lost_log_number(name) else {
            continue;
        };
        let wanted = match floor {
            WalFloor::Manifest(f) => n >= f,
            WalFloor::Lowest(_) => true,
        };
        if !wanted {
            continue;
        }
        let path = lost_dir.join(name);
        let in_wal = segs.binary_search(&n).is_ok();
        let counts = if in_wal {
            !wal::is_another_stores(fs, &path, n, log.key, &mut |_| {}).unwrap_or(false)
        } else {
            may_hold_record(fs, &path, n, log)
        };
        if !counts {
            continue;
        }
        // A file that cannot be opened for its length counts nothing more
        // (it may not exist any more).
        let len = fs.open(&path).map_or(0, |f| f.len());
        let e = if in_wal { &mut copies } else { &mut whole }
            .entry(n)
            .or_insert(0);
        *e = (*e).max(len);
    }
    let mut bytes = whole.values().fold(0u64, |a, &b| a.saturating_add(b));
    for (&n, &len) in &copies {
        let now = fs.open(&wal::segment_path(dir, n)).map_or(0, |f| f.len());
        bytes = bytes.saturating_add(len.saturating_sub(now));
    }
    let max = whole.keys().copied().max();
    (bytes, max)
}

/// The segments of `segs` that `Db::open` with `paranoid_checks` would refuse
/// once the new floor segment is above them (its `below_damaged`: off the
/// chain, below the tail, header bad, holding a record), ascending. Every old
/// segment is off the new chain, so each such one is set aside before the
/// commit. Two kinds, by place:
///
/// - one counted lost (`lost`): a segment newer than the old tail that the
///   chain marks damaged, the floor segment when no chain reads from it, one
///   below the chain on the manifest-lost path;
/// - one below `limit` (the old tail, or the floor when no chain reads)
///   and off the old chain (`chain`), not counted: below the manifest's
///   floor its records are in the tables already (open sets such a segment
///   aside too, and counts nothing lost).
///
/// A segment above `limit` that is not counted (a torn one newer than the
/// tail, with no record) is left to the moves after the commit. Reads
/// each candidate's header, and a bad-headed one whole.
fn set_aside(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    log: LogKey,
    segs: &[u64],
    chain: &[u64],
    lost: &[u64],
    limit: u64,
) -> Result<Vec<u64>> {
    let mut out = Vec::new();
    for &n in segs {
        if chain.contains(&n) || (n >= limit && !lost.contains(&n)) {
            continue;
        }
        let bad = match wal::header_valid_keyed(fs, dir, n, log.key) {
            Ok(valid) => !valid,
            Err(Error::InvalidArgument(_)) => false,
            Err(Error::Io(e)) if e.kind() == io::ErrorKind::NotFound => false,
            // Open refuses it with or without a record.
            Err(Error::Corruption(_)) => {
                out.push(n);
                continue;
            }
            Err(e) => return Err(in_file(e, &wal::segment_path(dir, n))),
        };
        if bad && wal_holds_record(fs, dir, n, log)? {
            out.push(n);
        }
    }
    Ok(out)
}

// ───────────────────────────── unreadable spots ─────────────────────────────

/// Whether a failed read says that the device cannot read the bytes asked for,
/// and not that the device or the file is gone. `EIO` on every Unix; on Linux
/// a direct read also returns the block layer's own codes, `ENODATA` for a bad
/// sector and `EILSEQ` for one that fails the device's integrity check. A
/// device that is gone may give `EIO` too: [`SpotFile::other_reads`] tells.
fn is_spot(e: &io::Error) -> bool {
    e.raw_os_error().is_some_and(|c| SPOT_CODES.contains(&c))
}

/// The OS error codes of [`is_spot`] here: `EIO`, and on Linux also `ENODATA`
/// and `EILSEQ`, whose numbers mean other errors elsewhere.
const SPOT_CODES: &[i32] = if cfg!(target_os = "linux") {
    &[5, 61, 84]
} else if cfg!(unix) {
    &[5]
} else {
    &[]
};

/// How often a page of a range that failed is read alone before it counts as
/// unreadable.
const PAGE_TRIES: u32 = 3;

/// The pages [`SpotFile::other_reads`] tries, spread over the file.
const OTHER_PAGES: u64 = 9;

/// A table file whose unreadable pages read as zeros, which verify as nothing
/// (see "Unreadable spots" at the top). Any other error is returned.
#[derive(Debug)]
struct SpotFile {
    file: Arc<dyn ReadableFile>,
    /// Where a read last succeeded; `u64::MAX` before the first.
    good: AtomicU64,
}

impl SpotFile {
    fn new(file: Arc<dyn ReadableFile>) -> SpotFile {
        SpotFile {
            file,
            good: AtomicU64::new(u64::MAX),
        }
    }

    /// Fills `buf` (one page at most) from `at`, in up to [`PAGE_TRIES`] reads.
    /// A page that does not read is an error here ([`is_spot`]).
    fn read_spot(&self, at: u64, buf: &mut [u8]) -> io::Result<()> {
        let mut tries = 1;
        loop {
            match self.file.read_exact_at(at, buf) {
                Ok(()) => {
                    self.good.store(at, Atomic::Relaxed);
                    return Ok(());
                }
                Err(e) if is_spot(&e) && tries < PAGE_TRIES => tries += 1,
                Err(e) => return Err(e),
            }
        }
    }

    /// Fills `buf` from `at` page by page, zeros for each page that does not
    /// read.
    #[cold]
    fn read_around(&self, at: u64, buf: &mut [u8]) -> io::Result<()> {
        let mut bad = None;
        for (i, page) in buf.chunks_mut(PAGE_SIZE).enumerate() {
            match self.read_spot(at + (i * PAGE_SIZE) as u64, page) {
                Ok(()) => {}
                Err(e) if is_spot(&e) => {
                    page.fill(0);
                    bad = Some(e);
                }
                Err(e) => return Err(e),
            }
        }
        // Last, so that a device lost during these reads is seen.
        bad.map_or(Ok(()), |e| self.other_reads(&e))
    }

    /// After a page failed with `e`: `Ok` if another page of the file reads,
    /// so that the page is a bad spot; else an error that is none.
    #[cold]
    fn other_reads(&self, e: &io::Error) -> io::Result<()> {
        let last = (self.file.len() / PAGE_SIZE as u64).saturating_sub(1);
        let spread = (0..OTHER_PAGES).map(|i| last * i / (OTHER_PAGES - 1) * PAGE_SIZE as u64);
        let good = Some(self.good.load(Atomic::Relaxed)).filter(|&g| g != u64::MAX);
        let mut b = [0u8; PAGE_SIZE];
        for at in good.into_iter().chain(spread) {
            match self.file.read_exact_at(at, &mut b) {
                Ok(()) => return Ok(()),
                Err(e) if is_spot(&e) => {}
                Err(e) => return Err(e),
            }
        }
        Err(io::Error::new(
            e.kind(),
            format!("no page of the file reads, so the device or the file may be gone: {e}"),
        ))
    }
}

impl ReadableFile for SpotFile {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        match self.file.read_exact_at(offset, buf) {
            Ok(()) => {
                self.good.store(offset, Atomic::Relaxed);
                Ok(())
            }
            Err(e) if is_spot(&e) => self.read_around(offset, buf),
            Err(e) => Err(e),
        }
    }

    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        match self.file.read_block(offset, len, spare) {
            Ok(b) => {
                self.good.store(offset, Atomic::Relaxed);
                Ok(b)
            }
            Err(e) if is_spot(&e) => {
                let mut b = AlignedBuf::zeroed(len, PAGE_SIZE)?;
                self.read_around(offset, &mut b)?;
                BlockBuf::new(b, 0, len)
            }
            Err(e) => Err(e),
        }
    }

    fn len(&self) -> u64 {
        self.file.len()
    }
}

// ───────────────────────────── salvage cursors ─────────────────────────────

/// Pages of one table read at once: one reused buffer of at most `cap`
/// pages.
#[derive(Debug)]
struct Window {
    buf: Option<BlockBuf>,
    /// The buffer holds pages `first..first + n`.
    first: u32,
    n: u32,
    cap: u32,
}

impl Window {
    fn new(cap: u32) -> Window {
        Window {
            buf: None,
            first: 0,
            n: 0,
            cap: cap.max(1),
        }
    }

    /// Makes pages `start..start + need` resident, reading from `start` up
    /// to `end` (at most `cap` pages, or `need`). Whether it read: then what
    /// was checked of the pages it held before is to be checked again.
    fn ensure(&mut self, f: &dyn ReadableFile, start: u32, need: u32, end: u32) -> Result<bool> {
        let (s, e) = (u64::from(start), u64::from(start) + u64::from(need));
        if self.buf.is_some()
            && s >= u64::from(self.first)
            && e <= u64::from(self.first) + u64::from(self.n)
        {
            return Ok(false);
        }
        let n = end.saturating_sub(start).min(self.cap).max(need);
        let spare = self.buf.take();
        let len = n as usize * PAGE_SIZE;
        let b = f.read_block(s * PAGE_SIZE as u64, len, spare)?;
        if b.len() != len {
            return Err(Error::corruption("repair: a short read of a table"));
        }
        self.buf = Some(b);
        self.first = start;
        self.n = n;
        Ok(true)
    }

    /// Resident page `p`.
    fn page(&self, p: u32) -> Option<&PageBuf> {
        let i = p.checked_sub(self.first).filter(|&i| i < self.n)? as usize;
        self.buf.as_deref()?.as_chunks::<PAGE_SIZE>().0.get(i)
    }

    /// Bytes `from..to` counted from resident page `p`'s first byte.
    fn bytes(&self, p: u32, from: usize, to: usize) -> Option<&[u8]> {
        let i = p.checked_sub(self.first).filter(|&i| i < self.n)? as usize;
        let at = i.checked_mul(PAGE_SIZE)?;
        self.buf
            .as_deref()?
            .get(at.checked_add(from)?..at.checked_add(to)?)
    }
}

/// What a salvaged entry's value is.
#[derive(Debug, Clone, Copy)]
enum Class {
    Tomb,
    /// Bytes `start..end` of the key page.
    Inline(usize, usize),
    /// Bytes `start..end` of the group's run, every run page of it
    /// verified.
    Run(usize, usize),
    /// A large extent, checked when the merge consumes the entry.
    Large(LargeRef),
    /// Key and seq verified, the value not (a run page that does not match
    /// its `rhash`): a point tombstone at its seq.
    Lost,
    /// An ILV value whose bytes cross from the carried page into the key
    /// page's own pages, every page it touches verified, copied into the
    /// reader's buffer (the two parts are not adjacent in the file).
    Owned,
    /// A packed value (kind 2 or 5) whose stored bytes verified, decoded with
    /// its slot's checked dictionary into the reader's `decoded` buffer: the
    /// raw value, written raw.
    Decoded,
}

/// A large extent's pages, read from the table file a segment (at most 16
/// pages) at a time.
struct FileLarge<'f> {
    file: &'f dyn ReadableFile,
    /// The large region: logical pages `base..end`.
    base: u32,
    end: u32,
    buf: Vec<PageBuf>,
    /// An I/O error other than a short file: returned, not taken for a
    /// lost value.
    io: Option<Error>,
}

impl LargePages for FileLarge<'_> {
    fn pages(&mut self, rel: usize, n: usize) -> Result<&[PageBuf]> {
        let p = u32::try_from(rel)
            .ok()
            .and_then(|r| self.base.checked_add(r))
            .filter(|&p| u64::from(p) + n as u64 <= u64::from(self.end))
            .ok_or_else(|| Error::corruption("repair: a large extent past the large region"))?;
        self.buf.clear();
        self.buf.resize(n, [0u8; PAGE_SIZE]);
        let at = u64::from(p) * PAGE_SIZE as u64;
        if let Err(e) = self.file.read_exact_at(at, self.buf.as_flattened_mut()) {
            if e.kind() != io::ErrorKind::UnexpectedEof {
                self.io = Some(Error::Io(io::Error::new(e.kind(), e.to_string())));
            }
            return Err(e.into());
        }
        Ok(&self.buf)
    }
}

/// One table's salvage: its group region walked from page 0 by `p + 1 +
/// run_pages`, each key page verified on its own (checksum and every page
/// rule), its run pages by their `rhash`. A page that does not verify starts a
/// lost range; the walk goes on to the next page that verifies as a key page.
/// The index and the filter are never read.
struct TableReader {
    input: usize,
    /// The table's file number (the merge's tie on equal `(key, seq)` goes to
    /// the higher number).
    number: u64,
    file: SpotFile,
    win: Window,
    k: &'static Kernels,
    /// The parse context: `group_pages` is the walk's bound.
    ctx: TableContext,
    cands: Vec<Cutoffs>,
    bound: u32,
    /// The large region's context (`group_pages` = its first page) and end.
    large_ctx: TableContext,
    large_end: u32,
    /// The next page to try as a key page, once the group is done.
    p: u32,
    in_group: bool,
    g_page: u32,
    g_n: usize,
    g_i: usize,
    g_run: u32,
    /// Bit `j`: run page `j` of the group verified (on an ILV table, covered
    /// page `j`).
    g_ok: u64,
    /// The table is an ILV table; the current key page's range head and its
    /// first covered page (`base`).
    ilv: bool,
    g_head: usize,
    g_base: u32,
    /// A value crossing from the carried page ([`Class::Owned`]).
    owned: Vec<u8>,
    /// The first page of the stretch the walk could not parse.
    skip_from: Option<u32>,
    /// The stretch pages that may be value pages no surviving key page covers,
    /// ascending: counted once no key page later than 16 pages past one can
    /// carry it, unless a surviving key page covers it first. At most 17 at a
    /// time.
    unref: Vec<u32>,
    /// The table's codec context, from its footer (`derive_codec`: no footer,
    /// so each key page's own `codec`, `dict` and `aux` are taken as the
    /// footer's would be; its slot-0 packed entries are still decoded, and
    /// those of slots 1 and up are lost with the directory).
    derive_codec: bool,
    /// `dicts[s]` is slot `s`'s dictionary (slot 0: none), read and checked
    /// (F14) at open; `None` for a slot that failed (its packed entries are
    /// lost). Empty on a codec-0 table; without a footer only slot 0 (no
    /// dictionary to read).
    dicts: Vec<Option<crate::compress::TableDict>>,
    /// The decoder (made at the first packed entry, fixed in size:
    /// [`crate::compress::DECODER_CONTEXT_BYTES`]), the slot it is bound to,
    /// and the decoded value ([`Class::Decoded`], at most 65,536 bytes).
    decoder: Option<crate::compress::ValueDecoder>,
    bound_slot: Option<u16>,
    decoded: Vec<u8>,
    /// The current entry is a packed one whose value is lost, and the lost
    /// range of such entries being built (adjacent ones coalesce).
    packed_lost: bool,
    lost_run: Option<KeyRange>,
    entry: PageEntry,
    class: Class,
    /// The last key of the last key page that verified.
    prev_last: Option<Vec<u8>>,
    /// The lower bound of the lost range being walked, if any.
    lost_lower: Option<Option<Vec<u8>>>,
    /// [`Input::open_end`].
    open_end: Option<u64>,
    smallest: Option<Vec<u8>>,
    largest: Option<Vec<u8>>,
}

impl TableReader {
    fn open(
        input: usize,
        t: &Input,
        fs: &Arc<dyn Fs>,
        dir: &Path,
        k: &'static Kernels,
    ) -> Result<TableReader> {
        let file = SpotFile::new(fs.open(&dir.join(&t.name))?);
        let cutoffs = t
            .cutoffs
            .first()
            .copied()
            .map_or_else(|| Cutoffs::new(0, 0), Ok)?;
        let bound = if t.index_lost { 0 } else { t.group_end };
        let large_end = t.large_first.saturating_add(t.large_pages).min(t.pages);
        // The footer's codec context, so a codec-4 key page parses (it was
        // junk under `NONE`).
        let codec = t
            .footer
            .as_ref()
            .map_or(crate::page::CodecContext::NONE, |f| f.codec.context());
        // With no footer the directory is lost, but slot 0 needs none: its
        // packed values are still decoded (from verified bytes, as with a
        // footer); slots 1 and up are lost.
        let dicts = match &t.footer {
            Some(f) if f.codec.codec_mask != 0 => load_dicts(&file, f, k)?,
            Some(_) => Vec::new(),
            None => vec![Some(crate::compress::TableDict::none())],
        };
        Ok(TableReader {
            input,
            number: t.number,
            file,
            win: Window::new(t.window),
            k,
            ctx: TableContext {
                object_id: t.id.object_id,
                seed: t.seed,
                cutoffs,
                group_pages: bound,
                large_pages: t.large_pages,
                // The footer's `ILV_TABLE`, or with no footer the flag every
                // parsed key page agreed on.
                ilv: t.ilv,
                codec,
            },
            cands: t.cutoffs.clone(),
            bound,
            large_ctx: TableContext {
                object_id: t.id.object_id,
                seed: t.seed,
                cutoffs,
                group_pages: t.large_first,
                large_pages: large_end.saturating_sub(t.large_first),
                // As `ctx`.
                ilv: t.ilv,
                codec,
            },
            large_end,
            p: 0,
            in_group: false,
            g_page: 0,
            g_n: 0,
            g_i: 0,
            g_run: 0,
            g_ok: 0,
            ilv: t.ilv,
            g_head: 0,
            g_base: 0,
            owned: Vec::new(),
            skip_from: None,
            unref: Vec::new(),
            derive_codec: t.footer.is_none(),
            dicts,
            decoder: None,
            bound_slot: None,
            decoded: Vec::new(),
            packed_lost: false,
            lost_run: None,
            entry: PageEntry {
                key: Vec::new(),
                seq: 0,
                kind: ValueKind::Tombstone,
                same_key: false,
                value: ValueLoc::None,
            },
            class: Class::Tomb,
            prev_last: None,
            // The planted `RepairTrustsIndex` with a bad index finds no key
            // page: the whole table is one lost range.
            lost_lower: t.index_lost.then(|| t.smallest.clone()),
            open_end: t.open_end,
            smallest: t.smallest.clone(),
            largest: t.largest.clone(),
        })
    }

    /// Whether page `p` (resident) verifies as a key page under one of the
    /// candidate cutoffs; its run pages if so.
    fn parse_at(&mut self, p: u32) -> Option<u32> {
        let b = self.win.page(p)?;
        if self.derive_codec {
            self.ctx.codec = page_codec(b);
        }
        for c in &self.cands {
            self.ctx.cutoffs = *c;
            if let Ok(v) = KeyPageView::parse_with_kernels(b, p, &self.ctx, self.k) {
                return Some(v.run_pages());
            }
        }
        None
    }

    /// Decodes entry `g_i` of the current group.
    fn decode(&mut self) -> Result<()> {
        let page = self
            .win
            .page(self.g_page)
            .ok_or_else(|| Error::corruption("repair: a key page not read"))?;
        let v = KeyPageView::trusted(page, self.g_page, self.k);
        if self.g_i >= v.len() {
            return Err(Error::corruption("repair: an entry past its key page"));
        }
        v.entry_into(self.g_i, &mut self.entry);
        let slot = v.dict();
        self.class = match self.entry.value {
            ValueLoc::None => Class::Tomb,
            ValueLoc::Inline { start, end } => Class::Inline(start, end),
            // An ILV value, as bytes `[head + start, head + end)` of the
            // covered pages, salvaged only when every covered page it touches
            // passed this key page's `rhash`.
            ValueLoc::Run { start, end } if self.ilv => {
                let (a, b) = (self.g_head + start as usize, self.g_head + end as usize);
                // The planted `IlvRepairJ1PastEnd`: `end / 4,096`, one page
                // past a value that ends on a page boundary.
                let j1 = if planted(Canary::IlvRepairJ1PastEnd) {
                    b / PAGE_SIZE
                } else {
                    b.saturating_sub(1).max(a) / PAGE_SIZE
                };
                let (j0, j1) = (a / PAGE_SIZE, j1);
                let ok = (j0..=j1).all(|j| j < 64 && self.g_ok & (1u64 << j) != 0);
                if !ok {
                    Class::Lost
                } else if self.g_head > 0 && j0 == 0 && j1 >= 1 {
                    let carried = self.win.bytes(self.g_base, a, PAGE_SIZE);
                    let own = self
                        .win
                        .bytes(self.g_page.saturating_add(1), 0, b - PAGE_SIZE);
                    match (carried, own) {
                        (Some(x), Some(y)) => {
                            self.owned.clear();
                            // Exactly one value (at most 65,535 bytes,
                            // the budget's bound), never a doubling.
                            self.owned.reserve_exact(x.len() + y.len());
                            self.owned.extend_from_slice(x);
                            self.owned.extend_from_slice(y);
                            Class::Owned
                        }
                        _ => Class::Lost,
                    }
                } else {
                    Class::Run(a, b)
                }
            }
            ValueLoc::Run { start, end } => {
                let (a, b) = (start as usize, end as usize);
                let ok = (a / PAGE_SIZE..b.div_ceil(PAGE_SIZE))
                    .all(|j| j < 64 && self.g_ok & (1u64 << j) != 0);
                if ok { Class::Run(a, b) } else { Class::Lost }
            }
            ValueLoc::Large(r) => Class::Large(r),
        };
        // A packed entry is salvaged only decoded, from verified stored bytes
        // with its slot's checked dictionary; else its value is lost (a point
        // tombstone, and a lost range). The planted `CcRepairLendsStored`
        // keeps the stored bytes.
        self.packed_lost = false;
        if matches!(
            self.entry.kind,
            ValueKind::PackedValue | ValueKind::PackedRun
        ) && !planted(Canary::CcRepairLendsStored)
        {
            self.class = self.unpack(slot);
            self.packed_lost = matches!(self.class, Class::Lost);
        }
        Ok(())
    }

    /// Decodes the current packed entry's stored bytes (its class) with slot
    /// `slot`'s dictionary: [`Class::Decoded`], or [`Class::Lost`] when the
    /// bytes did not verify, the slot has no checked dictionary (it failed
    /// F14, or the footer is lost and the slot is not 0) or the decode fails
    /// (F6, F7, F9).
    fn unpack(&mut self, slot: u16) -> Class {
        if matches!(self.class, Class::Lost | Class::Tomb | Class::Large(_)) {
            return Class::Lost;
        }
        let Some(Some(dict)) = self.dicts.get(usize::from(slot)) else {
            return Class::Lost;
        };
        let dec = match &mut self.decoder {
            Some(d) => d,
            None => match crate::compress::ValueDecoder::fixed(self.k.level()) {
                Ok(d) => self.decoder.insert(d),
                Err(_) => return Class::Lost,
            },
        };
        if self.bound_slot != Some(slot) {
            dec.rebind(dict);
            self.bound_slot = Some(slot);
        }
        let stored = value_of(
            &self.win,
            self.class,
            self.ilv,
            self.g_page,
            self.g_head,
            self.g_base,
            &self.owned,
            &[],
        );
        match dec.unpack_ref(stored) {
            Ok(v) => {
                if self.decoded.capacity() == 0 {
                    self.decoded.reserve_exact(crate::compress::MAX_RAW_LEN);
                }
                self.decoded.clear();
                self.decoded.extend_from_slice(v);
                Class::Decoded
            }
            Err(_) => Class::Lost,
        }
    }

    /// The lost range of packed entries, after entry `g_i` was decoded:
    /// extended by a lost one, else closed into `rep`.
    fn note_packed(&mut self, rep: &mut TableRepair) {
        if self.packed_lost {
            let key = Some(self.entry.key.clone());
            match &mut self.lost_run {
                Some(r) => r.upper = key,
                None => {
                    self.lost_run = Some(KeyRange {
                        lower: key.clone(),
                        upper: key,
                    })
                }
            }
        } else if let Some(r) = self.lost_run.take() {
            rep.lost_ranges.push(r);
        }
    }

    /// Counts the candidate pages no key page at or after `p` can still cover
    /// (all of them with `p` = `u32::MAX`).
    fn settle_unref(&mut self, p: u32, rep: &mut TableRepair) {
        let gone = self
            .unref
            .iter()
            .take_while(|&&c| u64::from(c) + u64::from(ILV_BACK) < u64::from(p))
            .count();
        rep.unreferenced_value_bytes += gone as u64 * PAGE_SIZE as u64;
        self.unref.drain(..gone);
    }

    /// Moves to the next entry; `false` at the table's end. Lost ranges
    /// go to `rep` as the walk closes them.
    fn next(&mut self, rep: &mut TableRepair) -> Result<bool> {
        loop {
            if self.in_group {
                if self.g_i + 1 < self.g_n {
                    self.g_i += 1;
                    self.decode()?;
                    self.note_packed(rep);
                    return Ok(true);
                }
                self.prev_last = Some(self.entry.key.clone());
                self.p = self.g_page.saturating_add(1 + self.g_run);
                self.in_group = false;
            }
            if self.p >= self.bound {
                if let Some(r) = self.lost_run.take() {
                    rep.lost_ranges.push(r);
                }
                if let Some(lower) = self.lost_lower.take() {
                    rep.lost_ranges.push(KeyRange {
                        lower,
                        upper: self.largest.clone(),
                    });
                } else if self
                    .open_end
                    .is_some_and(|n| rep.entries_recovered + rep.values_lost < n)
                {
                    // Every page left verified, and entries are missing: the
                    // file was cut after them.
                    rep.lost_ranges.push(KeyRange {
                        lower: self.prev_last.clone().or_else(|| self.smallest.clone()),
                        upper: self.largest.clone(),
                    });
                }
                self.skip_from = None;
                self.settle_unref(u32::MAX, rep);
                return Ok(false);
            }
            let p = self.p;
            self.settle_unref(p, rep);
            // On an ILV table the window starts up to 16 pages back, where the
            // key page's carried page may lie.
            let back = if self.ilv { p.min(ILV_BACK) } else { 0 };
            self.win
                .ensure(&self.file, p - back, back + 1, self.bound)?;
            let mut parsed = self.parse_at(p);
            let mut range = None;
            if let Some(run) = parsed {
                range = if self.ilv {
                    let page = self
                        .win
                        .page(p)
                        .ok_or_else(|| Error::corruption("repair: a key page not read"))?;
                    KeyPageView::trusted(page, p, self.k).ilv()
                } else {
                    None
                };
                let from = match range {
                    Some(r) if r.head > 0 => r.base.min(p),
                    _ => p,
                };
                let read = self
                    .win
                    .ensure(&self.file, from, p - from + 1 + run, self.bound)?;
                // The key page came in again with its group, and this time it
                // may not have read.
                if read && self.parse_at(p) != Some(run) {
                    parsed = None;
                }
            }
            if let Some(run) = parsed {
                let page = self
                    .win
                    .page(p)
                    .ok_or_else(|| Error::corruption("repair: a key page not read"))?;
                let v = KeyPageView::trusted(page, p, self.k);
                let mut ok = 0u64;
                if let Some(r) = range {
                    // L1: each covered page against this key page's
                    // `rhash` (its page numbers from its own head).
                    let skip = planted(Canary::IlvRepairSkipsRhash);
                    for j in 0..r.covered.min(64) {
                        if let (Some(no), Some(want)) = (v.covered_page(j), v.covered_hash(j))
                            && let Some(vp) = self.win.page(no)
                            && (skip || self.k.xxh3_4096(vp, crate::coding::SEED_FILE) == want)
                        {
                            ok |= 1 << j;
                        }
                    }
                } else {
                    for j in 0..run.min(64) {
                        if let Some(rp) = self.win.page(p + 1 + j)
                            && v.verify_run_page(j, rp).is_ok()
                        {
                            ok |= 1 << j;
                        }
                    }
                }
                // A surviving key page covers its carried page and its own
                // pages: none of them counts. The planted
                // `IlvRepairUnrefNextOnly` canary clears less: only the first
                // survivor after a stretch clears, its carried page, and the
                // rest counts at once.
                let first_after = self.skip_from.take().is_some();
                if let Some(r) = range {
                    let covered: Vec<u32> = (0..r.covered.min(64))
                        .filter_map(|j| v.covered_page(j))
                        .collect();
                    self.unref.retain(|c| !covered.contains(c));
                }
                if planted(Canary::IlvRepairUnrefNextOnly) {
                    if first_after {
                        rep.unreferenced_value_bytes += self.unref.len() as u64 * PAGE_SIZE as u64;
                    }
                    self.unref.clear();
                }
                self.g_head = range.map_or(0, |r| usize::from(r.head));
                self.g_base = range.map_or(p.saturating_add(1), |r| r.base);
                self.g_page = p;
                self.g_n = v.len();
                self.g_i = 0;
                self.g_run = run;
                self.g_ok = ok;
                self.in_group = true;
                self.decode()?;
                self.note_packed(rep);
                if let Some(lower) = self.lost_lower.take() {
                    rep.lost_ranges.push(KeyRange {
                        lower,
                        upper: Some(self.entry.key.clone()),
                    });
                }
                return Ok(true);
            }
            if self.lost_lower.is_none() {
                self.lost_lower = Some(self.prev_last.clone().or_else(|| self.smallest.clone()));
            }
            if self.ilv {
                // The stretch's first page is the key page the walk expected;
                // a later one whose trailer still names it a key page of this
                // table is a damaged key page (never a value page: ILV value
                // pages have no trailer).
                if self.skip_from.is_none() {
                    self.skip_from = Some(p);
                } else if !self.win.page(p).is_some_and(|b| {
                    table2::trailer_names(b, self.ctx.object_id, p, PAGE_TYPE_DATA)
                }) {
                    self.unref.push(p);
                }
            }
            self.p = p + 1;
        }
    }

    /// The current entry's value bytes (inline, run, owned or decoded).
    fn value(&self) -> &[u8] {
        value_of(
            &self.win,
            self.class,
            self.ilv,
            self.g_page,
            self.g_head,
            self.g_base,
            &self.owned,
            &self.decoded,
        )
    }

    /// Checks the large extent `r`, reading the value into `out` when
    /// given. `false` when it does not verify; an I/O error is `Err`.
    fn large(&self, r: &LargeRef, out: Option<&mut Vec<u8>>) -> Result<bool> {
        let mut src = FileLarge {
            file: &self.file,
            base: self.large_ctx.group_pages,
            end: self.large_end,
            buf: Vec::new(),
            io: None,
        };
        match page::check_large(r, &self.large_ctx, &mut src, out) {
            Ok(()) => Ok(true),
            Err(_) => match src.io.take() {
                Some(e) => Err(e),
                None => Ok(false),
            },
        }
    }
}

/// A reader's current value bytes for `class` (split from
/// [`TableReader::value`] so the decoder can borrow them).
#[allow(clippy::too_many_arguments)]
fn value_of<'a>(
    win: &'a Window,
    class: Class,
    ilv: bool,
    g_page: u32,
    g_head: usize,
    g_base: u32,
    owned: &'a [u8],
    decoded: &'a [u8],
) -> &'a [u8] {
    match class {
        Class::Inline(a, b) => win.page(g_page).and_then(|pg| pg.get(a..b)).unwrap_or(&[]),
        // An ILV value lies in one covered page run: from `base` when the
        // range starts fresh or the value is in the carried page, else in the
        // own pages after the key page.
        Class::Run(a, b) if ilv => if g_head > 0 && a >= PAGE_SIZE {
            win.bytes(g_page.saturating_add(1), a - PAGE_SIZE, b - PAGE_SIZE)
        } else {
            win.bytes(g_base, a, b)
        }
        .unwrap_or(&[]),
        Class::Run(a, b) => win.bytes(g_page.saturating_add(1), a, b).unwrap_or(&[]),
        Class::Owned => owned,
        Class::Decoded => decoded,
        _ => &[],
    }
}

/// A codec table's dictionaries, slot `s` at `[s]` (slot 0: none), each read
/// and checked (F14); a slot that fails, or whose pages are short, is `None`
/// (its packed entries are lost). The planted `CcRepairSkipsDictCheck` takes
/// the bytes unchecked. Any other I/O error is `Err`.
fn load_dicts(
    file: &dyn ReadableFile,
    f: &Footer,
    k: &Kernels,
) -> Result<Vec<Option<crate::compress::TableDict>>> {
    let c = &f.codec;
    let mut out = Vec::with_capacity(c.dicts.len() + 1);
    out.push(Some(crate::compress::TableDict::none()));
    let mut buf = Vec::new();
    for d in &c.dicts {
        let len = d.len as usize;
        buf.clear();
        buf.resize(len.div_ceil(PAGE_SIZE) * PAGE_SIZE, 0);
        let first = u64::from(c.dict_first) + u64::from(d.first);
        match file.read_exact_at(first * PAGE_SIZE as u64, &mut buf) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => {
                out.push(None);
                continue;
            }
            Err(e) => return Err(e.into()),
        }
        let ok =
            planted(Canary::CcRepairSkipsDictCheck) || table2::check_dict_bytes(&buf, d, k).is_ok();
        out.push(
            ok.then(|| crate::compress::TableDict::new(buf.get(..len).unwrap_or_default()).ok())
                .flatten(),
        );
    }
    Ok(out)
}

/// With no footer, the codec context a key page's own trailer `codec`, `dict`
/// and header `aux` imply (the trailer byte at `0xFF5`, the slot at `0xFF6`,
/// `aux` at `0x28`), so a codec-4 page still parses and its raw entries are
/// salvaged. Its slot-0 packed entries are decoded (no dictionary); those of
/// slots 1 and up are lost: the directory went with the footer.
fn page_codec(b: &PageBuf) -> crate::page::CodecContext {
    let codec = b[0xFF5];
    let dict = u16::from_le_bytes([b[0xFF6], b[0xFF7]]);
    let aux = u32::from_le_bytes([b[0x28], b[0x29], b[0x2A], b[0x2B]]);
    if codec != crate::page::CODEC_SIMDLZ {
        return crate::page::CodecContext::NONE;
    }
    let mut ids = [0u64; crate::page::MAX_DICTS];
    if let Some(id) = usize::from(dict)
        .checked_sub(1)
        .and_then(|s| ids.get_mut(s))
    {
        *id = u64::from(aux);
    }
    crate::page::CodecContext {
        codec_mask: crate::page::CODEC_MASK_SIMDLZ,
        dict_count: dict.min(crate::page::MAX_DICTS as u16) as u8,
        dict_ids: ids,
    }
}

/// One source of the merge.
enum Src {
    /// Tables whose point ranges are sorted and disjoint, read one at a
    /// time.
    Tables {
        list: Vec<usize>,
        at: usize,
        cur: Option<Box<TableReader>>,
    },
    /// The WAL's ops in key order.
    Wal { ops: WalOps, pos: Option<usize> },
}

impl Src {
    /// Moves to the next entry (the first, on the first call); `false` at
    /// the end.
    fn advance(
        &mut self,
        inputs: &mut [Input],
        fs: &Arc<dyn Fs>,
        dir: &Path,
        k: &'static Kernels,
    ) -> Result<bool> {
        match self {
            Src::Wal { ops, pos } => {
                let p = pos.map_or(0, |p| p + 1);
                *pos = Some(p);
                Ok(p < ops.ops.len())
            }
            Src::Tables { list, at, cur } => loop {
                if let Some(r) = cur {
                    let t = &mut inputs[r.input];
                    let more = r.next(&mut t.rep);
                    if more.map_err(|e| in_file(e, &dir.join(&t.name)))? {
                        return Ok(true);
                    }
                    *cur = None;
                }
                let Some(&i) = list.get(*at) else {
                    return Ok(false);
                };
                *at += 1;
                // A footer-less table whose key pages disagree on `FLAG_ILV`
                // is never read (one lost range).
                if !inputs[i].missing && !inputs[i].unsupported {
                    let r = TableReader::open(i, &inputs[i], fs, dir, k)
                        .map_err(|e| in_file(e, &dir.join(&inputs[i].name)))?;
                    *cur = Some(Box::new(r));
                }
            },
        }
    }

    fn wal_op(ops: &WalOps, pos: Option<usize>) -> Option<&WalOp> {
        ops.ops.get(pos?)
    }

    fn key(&self) -> &[u8] {
        match self {
            Src::Wal { ops, pos } => Self::wal_op(ops, *pos).map_or(&[], |o| ops.key(o)),
            Src::Tables { cur, .. } => cur.as_ref().map_or(&[], |r| &r.entry.key),
        }
    }

    fn seq(&self) -> Seq {
        match self {
            Src::Wal { ops, pos } => Self::wal_op(ops, *pos).map_or(0, |o| o.seq),
            Src::Tables { cur, .. } => cur.as_ref().map_or(0, |r| r.entry.seq),
        }
    }

    fn class(&self) -> Class {
        match self {
            Src::Wal { ops, pos } => match Self::wal_op(ops, *pos) {
                Some(o) if o.kind == Kind::Value => Class::Inline(0, o.value_len),
                _ => Class::Tomb,
            },
            Src::Tables { cur, .. } => cur.as_ref().map_or(Class::Tomb, |r| r.class),
        }
    }

    /// The rank of the current entry's source on a tie of `(key, seq)`, higher
    /// first: its table's number (an output is numbered above its inputs, so
    /// an obsolete leftover input ranks below the table that replaced it); the
    /// WAL above every table.
    fn tie_rank(&self) -> u64 {
        match self {
            Src::Wal { .. } => u64::MAX,
            Src::Tables { cur, .. } => cur.as_ref().map_or(0, |r| r.number),
        }
    }

    /// The input table of the current entry (none for the WAL).
    fn input(&self) -> Option<usize> {
        match self {
            Src::Wal { .. } => None,
            Src::Tables { cur, .. } => cur.as_ref().map(|r| r.input),
        }
    }

    fn value(&self) -> &[u8] {
        match self {
            Src::Wal { ops, pos } => Self::wal_op(ops, *pos).map_or(&[], |o| ops.value(o)),
            Src::Tables { cur, .. } => cur.as_ref().map_or(&[], |r| r.value()),
        }
    }

    fn large(&self, r: &LargeRef, out: Option<&mut Vec<u8>>) -> Result<bool> {
        match self {
            Src::Tables { cur: Some(t), .. } => t.large(r, out),
            _ => Ok(false),
        }
    }
}

/// Internal order of two sources' current entries: key ascending, seq
/// descending, then the higher table number, then the earlier source. Two
/// copies of one `(key, seq)` are one write, or, since bottom compactions zero
/// sequences, an obsolete leftover's `k@0` and the newer `k@0` of the table
/// that replaced it: the newer one comes first, and the drop rule keeps it.
/// The rule for twins (a lost copy steps aside for an intact twin) applies on
/// top of this order.
fn src_less(srcs: &[Src], a: usize, b: usize) -> bool {
    match srcs[a].key().cmp(srcs[b].key()) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => match srcs[a].seq().cmp(&srcs[b].seq()) {
            Ordering::Greater => true,
            Ordering::Less => false,
            Ordering::Equal => match srcs[a].tie_rank().cmp(&srcs[b].tie_rank()) {
                Ordering::Greater => true,
                Ordering::Less => false,
                Ordering::Equal => a < b,
            },
        },
    }
}

fn sift_down(heap: &mut [usize], srcs: &[Src], mut i: usize) {
    let n = heap.len();
    loop {
        let (l, r) = (2 * i + 1, 2 * i + 2);
        let mut m = i;
        if l < n && src_less(srcs, heap[l], heap[m]) {
            m = l;
        }
        if r < n && src_less(srcs, heap[r], heap[m]) {
            m = r;
        }
        if m == i {
            return;
        }
        heap.swap(i, m);
        i = m;
    }
}

/// Whether a source other than the heap's top (`heap[0]`) is at `(key,
/// seq)` with a value that may be intact (anything but a known lost
/// value; a large extent is checked only when it is consumed).
fn intact_twin(heap: &[usize], srcs: &[Src], key: &[u8], seq: Seq) -> bool {
    heap.iter().skip(1).any(|&j| {
        let s = &srcs[j];
        s.seq() == seq && s.key() == key && !matches!(s.class(), Class::Lost)
    })
}

/// The range tombstones, asked in ascending key order: the newest seq of
/// those that hold a key.
struct Cover {
    frags: Vec<SalvagedFrag>,
    next: usize,
    /// `(seq, index)` of every fragment started at or before the last key
    /// asked; those that ended before it are dropped as they surface.
    live: BinaryHeap<(Seq, usize)>,
}

impl Cover {
    fn new(mut frags: Vec<SalvagedFrag>) -> Cover {
        frags.sort_by(|a, b| a.start.cmp(&b.start));
        Cover {
            frags,
            next: 0,
            live: BinaryHeap::new(),
        }
    }

    /// The newest seq of a range tombstone holding `key` (0: none). Keys
    /// must come in ascending order.
    fn at(&mut self, key: &[u8]) -> Seq {
        while let Some(f) = self.frags.get(self.next)
            && f.start.as_slice() <= key
        {
            self.live.push((f.seq, self.next));
            self.next += 1;
        }
        while let Some(&(s, i)) = self.live.peek() {
            if self.frags[i].end.as_deref().is_some_and(|e| e <= key) {
                self.live.pop();
            } else {
                return s;
            }
        }
        0
    }
}

// ───────────────────────────── the merge ─────────────────────────────

/// The output tables, written (or, in a dry run, only counted) one after
/// another, cut at `table_bytes` of estimated raw entry bytes or at
/// `output_key_limit` keys.
struct Sink<'a> {
    fs: &'a Arc<dyn Fs>,
    dir: &'a Path,
    dry: bool,
    identity: Identity,
    table_opts: table2::Table2Options,
    encode: Option<Encode>,
    ledger: &'a Arc<Ledger>,
    table_bytes: u64,
    key_limit: u64,
    /// The next file number.
    next: u64,
    /// Every output's number, in key order.
    numbers: Vec<u64>,
    /// The finished outputs' records.
    metas: Vec<TableMeta>,
    cur: Option<OpenOut>,
}

struct OpenOut {
    out: Option<Output>,
    size: u64,
    keys: u64,
}

impl Sink<'_> {
    /// Appends one value stored at `seq`, whose original seq is at most
    /// `original` (the output's `max_seq` is the largest original seq;
    /// `original == seq` unless `seq` is 0).
    fn add(&mut self, key: &[u8], seq: Seq, original: Seq, value: &[u8]) -> Result<()> {
        if self
            .cur
            .as_ref()
            .is_some_and(|c| c.size >= self.table_bytes || c.keys >= self.key_limit)
        {
            self.cut()?;
        }
        if self.cur.is_none() {
            let number = db::alloc_number(&mut self.next)?;
            self.numbers.push(number);
            let out = if self.dry {
                None
            } else {
                Some(Output::create_build(
                    self.fs,
                    self.dir,
                    number,
                    &self.identity,
                    self.table_opts,
                    self.ledger,
                    self.encode.as_ref(),
                )?)
            };
            self.cur = Some(OpenOut {
                out,
                size: 0,
                keys: 0,
            });
        }
        if let Some(c) = self.cur.as_mut() {
            if let Some(o) = c.out.as_mut() {
                o.add_stored(key, seq, original, Kind::Value, value, true)?;
            }
            c.size = c
                .size
                .saturating_add(key.len() as u64)
                .saturating_add(value.len() as u64)
                .saturating_add(ENTRY_OVERHEAD);
            c.keys += 1;
        }
        Ok(())
    }

    /// Finishes the open output (synced, by `Output::finish`).
    fn cut(&mut self) -> Result<()> {
        if let Some(c) = self.cur.take()
            && let Some(o) = c.out
        {
            self.metas.push(o.finish()?);
        }
        Ok(())
    }

    /// A failed merge: every output it created is removed (best effort:
    /// no manifest names them, and open deletes any left).
    fn discard(&mut self) {
        self.cur = None;
        if !self.dry {
            discard_outputs(&**self.fs, self.dir, &self.numbers);
        }
    }
}

/// Removes the outputs `numbers`, which no manifest names, under either of
/// their names. Best effort.
fn discard_outputs(fs: &dyn Fs, dir: &Path, numbers: &[u64]) {
    for &n in numbers {
        let _ = fs.remove(&compaction::build_path(dir, n));
        let _ = fs.remove(&table_path(dir, n));
    }
    if !numbers.is_empty() {
        let _ = fs.sync_dir(dir);
    }
}

/// The streaming k-way merge: the WAL's ops and one cursor per table source,
/// in internal order. Per user key, its versions newest first: one a range
/// tombstone with a newer seq holds is dropped (as compaction's GC drops it);
/// the rest go through compaction's [`DropRule`] at `oldest = last_seq`,
/// bottom level (no snapshot is live offline), which keeps the newest version
/// unless it is a tombstone. A lost value (key and seq verified) is a point
/// tombstone at its seq. A large value is read (one at a time) only for the
/// version that is kept, and only checked otherwise. Counts each table entry
/// as recovered or as a lost value.
fn merge(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    k: &'static Kernels,
    plan: &mut Plan,
    wal: WalOps,
    last_seq: Seq,
    sink: &mut Sink<'_>,
) -> Result<()> {
    let mut srcs: Vec<Src> = Vec::with_capacity(plan.cursors.len() + 1);
    if !wal.ops.is_empty() {
        srcs.push(Src::Wal {
            ops: wal,
            pos: None,
        });
    }
    for c in &plan.cursors {
        srcs.push(Src::Tables {
            list: c.clone(),
            at: 0,
            cur: None,
        });
    }
    let mut heap = Vec::with_capacity(srcs.len());
    for (i, s) in srcs.iter_mut().enumerate() {
        if s.advance(&mut plan.inputs, fs, dir, k)? {
            heap.push(i);
        }
    }
    for i in (0..heap.len() / 2).rev() {
        sift_down(&mut heap, &srcs, i);
    }
    let mut cover = Cover::new(std::mem::take(&mut plan.frags));
    let mut rule = DropRule::new(last_seq, true);
    let skip_lost = planted(Canary::RepairSkipsTombstone);
    let mut cur_key: Vec<u8> = Vec::new();
    let mut started = false;
    // No version of the current key went through the rule yet.
    let mut first = true;
    let mut key_cover: Seq = 0;
    // The one large value held at a time.
    let mut large: Vec<u8> = Vec::new();
    while let Some(&w) = heap.first() {
        let s = &srcs[w];
        let seq = s.seq();
        if !started || cur_key.as_slice() != s.key() {
            cur_key.clear();
            cur_key.extend_from_slice(s.key());
            started = true;
            rule.next_key();
            first = true;
            key_cover = cover.at(&cur_key);
        }
        let covered = seq < key_cover;
        let (kind, recovered) = match s.class() {
            Class::Tomb => (Kind::Tombstone, true),
            Class::Inline(..) | Class::Run(..) | Class::Owned | Class::Decoded => {
                (Kind::Value, true)
            }
            Class::Lost => (Kind::Tombstone, false),
            Class::Large(r) => {
                large.clear();
                let want = !covered && first;
                let ok = s
                    .large(&r, want.then_some(&mut large))
                    .map_err(|e| match s.input() {
                        Some(i) => in_file(e, &dir.join(&plan.inputs[i].name)),
                        None => e,
                    })?;
                if ok {
                    (Kind::Value, true)
                } else {
                    (Kind::Tombstone, false)
                }
            }
        };
        if let Some(i) = s.input() {
            let rep = &mut plan.inputs[i].rep;
            if recovered {
                rep.entries_recovered += 1;
            } else {
                rep.values_lost += 1;
            }
        }
        // A lost copy of a (key, seq) another source still holds, maybe intact
        // (an obsolete leftover on the manifest-lost path), steps aside for
        // it: it would otherwise become a tombstone that drops the intact
        // value. The last copy left, if lost too, is the tombstone.
        let twin = !recovered && !covered && intact_twin(&heap, &srcs, &cur_key, seq);
        // The planted `RepairSkipsTombstone` drops a lost value instead of
        // passing its tombstone to the rule.
        if !covered && !twin && (recovered || !skip_lost) {
            let keep = rule.keep(seq, kind);
            first = false;
            if keep && kind == Kind::Value {
                let value = match s.class() {
                    Class::Large(_) => large.as_slice(),
                    _ => s.value(),
                };
                // An entry already stored at 0 lost its original seq; its
                // source table's `max_seq` (the largest original seq it holds)
                // bounds it. Repair never zeroes: every other entry keeps its
                // own seq.
                let original = match (seq, s.input()) {
                    (0, Some(i)) => plan.inputs[i].max_seq,
                    _ => seq,
                };
                sink.add(&cur_key, seq, original, value)?;
            }
        }
        if srcs[w].advance(&mut plan.inputs, fs, dir, k)? {
            sift_down(&mut heap, &srcs, 0);
        } else {
            heap.swap_remove(0);
            sift_down(&mut heap, &srcs, 0);
        }
    }
    sink.cut()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frag(s: &str, e: Option<&str>, seq: Seq) -> SalvagedFrag {
        SalvagedFrag {
            start: s.as_bytes().to_vec(),
            end: e.map(|e| e.as_bytes().to_vec()),
            seq,
        }
    }

    /// `EIO` is an unreadable spot on every Unix, 61 and 84 only on Linux
    /// (elsewhere they are other errors), and no other code or kind is one.
    #[test]
    fn the_error_codes_of_an_unreadable_spot() {
        let linux = cfg!(target_os = "linux");
        for code in 0..200 {
            let want = code == 5 && cfg!(unix) || [61, 84].contains(&code) && linux;
            let e = io::Error::from_raw_os_error(code);
            assert_eq!(is_spot(&e), want, "code {code}");
        }
        assert!(!is_spot(&io::ErrorKind::UnexpectedEof.into()));
    }

    #[test]
    fn cover_is_the_newest_holding_fragment() {
        let mut c = Cover::new(vec![
            frag("c", Some("f"), 5),
            frag("a", Some("d"), 9),
            frag("e", None, 3),
        ]);
        assert_eq!(c.at(b"0"), 0);
        assert_eq!(c.at(b"a"), 9);
        assert_eq!(c.at(b"c"), 9);
        assert_eq!(c.at(b"d"), 5, "[a, d) ends before d");
        assert_eq!(c.at(b"e"), 5);
        assert_eq!(c.at(b"f"), 3, "[c, f) ends before f; [e, inf) holds");
        assert_eq!(c.at(b"zzz"), 3);
    }

    #[test]
    fn json_strings_and_keys_escape() {
        let mut s = String::new();
        json_str(&mut s, "a\"b\\c\n\u{1}");
        assert_eq!(s, "\"a\\\"b\\\\c\\n\\u0001\"");
        let mut s = String::new();
        json_ranges(
            &mut s,
            &[KeyRange {
                lower: Some(vec![0x00, 0xab]),
                upper: None,
            }],
        );
        assert_eq!(s, "[{\"lower\":\"00ab\",\"upper\":null}]");
    }

    #[test]
    fn window_holds_one_group_at_least() {
        assert_eq!(window_pages(0, 1), 1);
        assert_eq!(window_pages(0, 100), 16);
        assert_eq!(window_pages(2, 3), 3);
        assert_eq!(window_pages(64, 1000), 65);
        assert_eq!(window_pages(500, 1000), 65);
        assert_eq!(window_pages(64, 10), 65, "a group is never cut");
    }
}
