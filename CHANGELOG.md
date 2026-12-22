# Changelog

This file follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow the policy in [README.md](README.md#versions-and-compatibility).

## Unreleased (1.0.0)

Nothing has been released yet. This section says what 1.0 offers.

### Added

**Storage**
- An embedded LSM key-value engine, the `gluon-storage` crate. Keys are at most 1 KiB and values at most 64 MiB.
- `put`, `delete`, `get` and `multi_get`. A `WriteBatch` is atomic: recovery applies all of it or none.
- Flushes and compactions run on background threads by default.
- One memory budget for the in-memory structures (`Options::memory_budget`, default and minimum 256 MiB).
- A block cache (8 MiB by default), an optional entry cache (off by default), and optional uncached table I/O (`StdFs::uncached`).
- SIMD kernels chosen at run time, with scalar code on other CPUs.

**Durability**
- A write-ahead log. `put`, `delete` and `delete_range` do **not** sync it by default. To make a write survive a power loss, set `Options::sync_writes`, pass `sync = true` to `Db::write`, or call `Db::sync_wal`.
- Checksums on log records, table pages and the manifest. Damaged data is reported as an error.
- A failed write or sync poisons the store: later writes return `Poisoned` until you reopen it.
- A reserve file that keeps disk space free, so a store can reopen after the disk filled up.
- A read-only open that writes nothing.
- One open `Db` per store, enforced by a lock file.

**Snapshots and iterators**
- `Db::snapshot`, with `get_at` and `scan_at`.
- `scan`, and an iterator that moves forward and backward, with lower and upper bounds, snapshot reads and a keys-only mode.

**Range deletes**
- `Db::delete_range` deletes `[start, end)`, or everything from `start` on. It can also be an operation in a `WriteBatch`.

**Compression**
- Values are compressed by default with `simdlz`, an LZ4-class codec, with a dictionary per table. See [COMPRESSION.md](COMPRESSION.md).

**Checkpoint**
- `Db::checkpoint` writes a consistent copy of an open store to a new directory.

**Verify and repair**
- `Db::verify` checks the live tables and log without changing anything.
- `repair` rebuilds a closed store from what still verifies. It moves the original files to `lost/` and reports what was lost.

**Statistics**
- `Db::stats`, `Db::background_error`, `Db::memory_usage` and `Db::io_stats`.

**Tools**
- `gluon-fsck` verifies a store, and repairs it with `--repair` (`--dry-run` reports without changing anything).

**On disk**
- The format is specified in [FORMAT.md](FORMAT.md) and is frozen for 1.x.

### Known limits

**Platforms and testing**
- Unix only. The file system layer uses Unix APIs.
- On x86, the SSE4.2 code has run on one real machine (Intel Ivy Bridge, Linux). The AVX2 code has run only under emulation, where it matched the scalar code. The AVX-512 code has never run. The speed of AVX2 and AVX-512 is unmeasured. Each is selected on CPUs that support it.
- Power loss has been tested in a simulator only, not on real hardware.
- `O_DIRECT` on Linux has run only in Docker.

**Memory**
- A single batch larger than the memtables' share of the budget is still accepted. It borrows unused table-metadata memory, and the total can pass the budget until that batch is flushed.
- Repair does not count the large value it is copying (up to 64 MiB), or the log it replays, in its budget check. A repair of very large values can pass the memory budget.
- Resident memory can be well above the budget, because the system allocator may keep freed memory (seen on macOS).
- At the default budget, a block cache above 9,865,180 bytes turns compression dictionaries off, and above 21,268,568 bytes the open fails.

**Range deletes**
- Two tables (or the tables of L0) that hold extreme range deletes can't be merged while a snapshot is held. `compact_all` then returns `OverBudget`. Nothing is lost. Drop old snapshots and call it again.
- If the range deletes in L0, or in one deeper table, are more than one compaction can hold in memory, writes return `OverBudget`. Reads keep working. Drop old snapshots and iterators, or raise `memory_budget`.

**Operation**
- A held snapshot keeps old versions on disk. A held iterator keeps replaced files on disk.
- A failed background flush or compaction poisons the store. `Db::background_error` and `Db::close` return the cause. Dropping the `Db` without `close` reports nothing and does not sync the log.
- A checkpoint on the same file system shares table files with the store through hard links. It does not protect against a failing disk. There is no incremental backup.
- `compact_all` does not always rewrite a store after settings change. See [Changing settings on a store](COMPRESSION.md#changing-settings-on-a-store).
- If the manifest is lost, a repair can bring back deleted or overwritten values. The repair report sets `leftover_risk`.
- `gluon-fsck --repair` writes tables with the default settings, so it compresses a store that was written without compression.
