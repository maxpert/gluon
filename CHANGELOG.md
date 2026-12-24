# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). From version 1.0.0, versions follow the policy in the [README](README.md#versions-and-compatibility).

## [Unreleased]

### Added

**Reads and writes**

- `put`, `get`, `multi_get` and `delete`, with keys of up to 1 KiB and values of up to 64 MiB.
- `WriteBatch`: several operations applied as one atomic write.
- `delete_range`: deletes every key in `[start, end)`, or every key from `start` on.
- `scan`, and an iterator that moves forward and backward, with bounds, snapshot reads and a keys-only mode.
- Snapshots, read with `get_at` and `scan_at` or through an iterator.

**Storage**

- Flushes and compactions on background threads. A large compaction runs on several (`Options::compaction_threads`).
- One memory budget for the engine's in-memory structures (`Options::memory_budget`).
- A block cache, an optional entry cache, and optional direct I/O for tables (`StdFs::uncached`).
- Value compression with a dictionary per table, on by default. See [COMPRESSION.md](COMPRESSION.md).
- SIMD code paths chosen at run time, with scalar code on other CPUs.
- A documented on-disk format. See [FORMAT.md](FORMAT.md).

**Durability**

- A write-ahead log. Writes are not synced by default; see [Durability](README.md#durability).
- Checksums on log records, tables and the manifest.
- A reserve file, so that a store can reopen after its disk filled up.
- A read-only open that writes nothing.
- A lock file that keeps a store from being opened twice.

**Operations**

- `Db::checkpoint`: a consistent copy of an open store.
- `Db::verify`: checks a store's tables and log without changing them.
- `repair`: rebuilds a damaged, closed store from what is still intact.
- `gluon-fsck`: a command-line tool to verify and repair a store.
- `Db::stats`, `Db::background_error`, `Db::memory_usage` and `Db::io_stats` for monitoring.

[Unreleased]: https://github.com/maxpert/gluon/commits/main
