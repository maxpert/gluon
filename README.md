# Gluon

Gluon is an embedded key-value store written in Rust. It is a log-structured merge tree (LSM): it runs inside your process, keeps ordered byte-string keys and values on local disk, and uses SIMD instructions (NEON, SSE4.2, AVX2, AVX-512) in its hot paths.

**Status: pre-1.0, no release yet.** The API and the on-disk format can still change. Do not use it for data that you cannot lose or recreate.

## Features

- `put`, `get`, `multi_get`, `delete`, range scans, and iterators in both directions
- Atomic write batches, and range deletes that cost one write for any number of keys
- Snapshots, and use from several threads
- Zero-copy reads from the block cache (`get_pinned`, `scan_pinned`), and reads of part of a value (`get_part`)
- Compression, on by default
- A write-ahead log, and checksums on log records, tables and metadata
- One memory budget for the engine (256 MiB by default)
- Online checkpoints, and a tool to check and repair a store
- A [documented on-disk format](FORMAT.md)

Keys can be up to 1 KiB and values up to 64 MiB.

## Quick start

Gluon is not on crates.io yet. Clone this repository next to your project and depend on it by path. It needs a Unix system and Rust 1.95 or later.

```toml
[dependencies]
gluon-storage = { path = "../gluon/crates/gluon-storage" }
```

```rust
use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::StdFs;
use gluon_storage::{Db, IterOptions, Options, WriteBatch};

fn main() -> gluon_storage::Result<()> {
    // Opens the store in `my-store`, or creates it.
    let db = Db::open(Arc::new(StdFs), Path::new("my-store"), Options::default())?;

    // By default this does not sync the log: a power loss can lose the write.
    db.put(b"apple", b"1")?;
    assert_eq!(db.get(b"apple")?, Some(b"1".to_vec()));

    // A batch is applied whole or not at all. `true` syncs the log.
    let mut batch = WriteBatch::new();
    batch.put(b"banana", b"2").put(b"cherry", b"3").delete(b"apple");
    db.write(&batch, true)?;

    // The keys from "b" on, in order.
    let mut keys = Vec::new();
    let mut it = db.iter(IterOptions::default().lower_bound(b"b"))?;
    it.seek_to_first()?;
    while let Some(key) = it.key() {
        keys.push(key.to_vec());
        it.next()?;
    }
    assert_eq!(keys, [b"banana".to_vec(), b"cherry".to_vec()]);
    drop(it); // It borrows the store.

    // Syncs the log and reports any background error.
    db.close()?;
    Ok(())
}
```

For the full API documentation, run `cargo doc -p gluon-storage --no-deps --open`.

## Performance

The [YCSB](https://github.com/brianfrankcooper/YCSB) core workloads against RocksDB 11.8.1, with compression on. RocksDB used each codec on every level:

| | Gluon | RocksDB, LZ4 | RocksDB, ZSTD |
|---|---:|---:|---:|
| **Operations per second** (higher is better) | | | |
| A: half reads, half updates | 287k | 262k | 200k |
| B: 95% reads, 5% updates | 336k | 316k | 305k |
| C: reads only | 232k | 218k | 214k |
| D: 95% reads, mostly of the newest rows, 5% inserts | 899k | 830k | 755k |
| E: 95% scans of 1 to 100 rows, 5% inserts | 59.5k | 52.7k | 40.1k |
| F: half reads, half read-modify-writes | 224k | 209k | 182k |
| **Highest peak memory of the six** | 114 MB | 116 MB (tie) | 162 MB |
| **Size on disk after loading** | 347 MB | 327 MB | 267 MB |

500,000 rows of 1.1 KB, 8 threads, no cache in either engine, log not synced, medians of 5 rounds, on an Apple M3 Pro with a RAM disk. **Results on an SSD will differ.**

Without compression, Gluon was 6% to 12% faster in all six. Its store took 688 MB, that of RocksDB 596 MB.

RocksDB was better in:

- **Size on disk,** and **bytes written** in A and F: 474 and 310 MB with LZ4, against 511 and 342 MB.
- **Memory** in B, D and E: 51, 51 and 19 MB with LZ4, against 74, 75 and 35 MB.
- **The slowest 1%** of updates in A (130 µs or more with LZ4, 156 µs in Gluon) and of read-modify-writes in F (150 against 160 µs).
- **Merges of big values** on one thread, in older tests with BlobDB (big values in separate files).

[BENCHMARKS.md](BENCHMARKS.md) has all results and their limits. [`benchmarks/ycsb`](benchmarks/ycsb/README.md) repeats the YCSB runs on your machine.

## Durability

- **Writes are not synced by default.** Every write goes to the log before it returns, so a killed process loses no write that has returned. A power loss can lose recent writes. To prevent that, set `Options::sync_writes`, pass `sync = true` to `Db::write`, or call `Db::sync_wal`.
- **Batches are atomic.** After a crash, a batch is there in full or not at all.
- **Errors are not hidden.** After a failed write, sync, flush or compaction, the store refuses writes with `Poisoned` until you reopen it. Reads keep working. `Db::background_error` returns the cause.
- **Damage is reported.** If the log shows that synced data was damaged, the open fails with `Corruption`. Damage at the very end of the log can look like an interrupted write; recovery then stops before it.
- **Full disks are planned for.** A reserve file (256 MiB by default) keeps space free for reopening the store when the disk is full.
- **Close the store.** `Db::close` syncs the log and returns any background error. Dropping a `Db` does neither.

## Settings

The defaults are a reasonable start. For a 1 GiB cache:

```rust
let mut options = Options::default();
options.block_cache_bytes = 1 << 30;
options.memory_budget = 1280 << 20;
```

[COMPRESSION.md](COMPRESSION.md) explains the compression settings. Other options:

- `memory_budget` (256 MiB, the minimum), `block_cache_bytes` (8 MiB) and `memtable_bytes` (64 MiB). The budget must hold 3 × `memtable_bytes`, `block_cache_bytes` and about 56 MiB.
- `entry_cache_share` (50): the percentage of `block_cache_bytes` that holds single rows which are read often, instead of blocks. `0..=50`; 0 turns it off.
- `sync_writes` (off): sync the log on every write.
- `background` (`Threads`): where flushes and compactions run. `Inline` runs them inside the write that triggers them.
- `compaction_threads` (0: the number of cores, at most 4): the most threads for one large compaction. With compression on, the default budget has room for at most three, fewer with small rows.
- `StdFs::uncached()` in place of `StdFs`: table reads bypass the operating system's file cache.

## Operations

**Backup.** `Db::checkpoint` writes a consistent copy of an open store to a new directory. On the same file system the copy shares table files through hard links, so it does not protect against a failing disk. Run `Db::verify` on the copy before you rely on it.

**Check and repair.** `gluon-fsck` checks a closed store. With `--repair` it rebuilds the store from what is intact, moves the original files to `lost/` and reports what was lost.

```sh
cargo run --release -p gluon-storage --bin gluon-fsck -- /path/to/store
cargo run --release -p gluon-storage --bin gluon-fsck -- /path/to/store --repair --dry-run
```

**Monitoring.** `Db::stats` does no I/O and is safe to poll. Watch these signals:

| Signal | Meaning | What to do |
|---|---|---|
| `Db::background_error()` is `Some` | A write, flush or compaction failed, and writes are refused | Fix the cause, then reopen the store |
| `stalls` or `compaction_backlog_bytes` keep growing | Compaction is falling behind | Write more slowly |
| `retention.oldest_snapshot_behind` keeps growing | An old snapshot keeps old versions on disk | Drop the snapshot |
| `retention.obsolete_table_bytes` stays above 0 | An old iterator keeps replaced files on disk | Drop the iterator |
| `Db::bad_tables()` is not empty | A compaction found damaged tables and set them aside | Run `gluon-fsck --repair` |
| Writes or `compact_all` return `OverBudget` | Range deletes need more memory than one compaction has | Drop old snapshots and iterators and try again, or raise `memory_budget` |
| `Db::iter` returns `OverBudget` | Open iterators hold too many flushed memtables | Drop some iterators and try again |

## Limitations

- Unix only. CI covers Linux on x86-64 and ARM64, and macOS on ARM64.
- The speed of the AVX2 and AVX-512 code has not been measured.
- Power loss has been tested in a simulator, not on real hardware. Direct I/O on Linux has had only light testing.
- `memory_budget` covers the engine's own structures, not the whole process. It does not count values that a read returned, or memory that the system allocator keeps. One batch larger than the memtables, or a repair of very large values, can exceed it.
- One keyspace; no transactions, merge operators or async API.
- Only one `Db` can have a store open at a time, and there is no incremental backup.
- If the manifest (the list of live tables) is lost, a repair can bring back deleted or overwritten values. The report then sets `leftover_risk`.

## Versions and compatibility

From version 1.0.0 on:

- **API.** `gluon-storage` follows [semantic versioning](https://semver.org/), except for items marked `#[doc(hidden)]`. Raising the minimum Rust version is a minor release.
- **Stores.** Every 1.x release reads stores written by any 1.x release. An older release refuses a store that uses a feature it does not know, and leaves it unchanged. [FORMAT.md](FORMAT.md#7-what-is-frozen-and-compatibility) has the exact rules.

## Contributing and license

[CONTRIBUTING.md](CONTRIBUTING.md) covers building, testing and the code rules. [CHANGELOG.md](CHANGELOG.md) lists what each release has. The license is the [Apache License 2.0](LICENSE).
