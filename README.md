# Gluon

Gluon is an embedded key-value storage engine written in Rust. It is a log-structured merge tree (LSM) that runs inside your process, stores ordered byte-string keys and values on local disk, and uses SIMD instructions (NEON, SSE4.2, AVX2, AVX-512) in its hot paths.

**Status: pre-1.0.** Nothing has been released yet, and the API can still change. The [compatibility policy](#versions-and-compatibility) starts with version 1.0.0.

## Features

- `put`, `get`, `multi_get`, `delete`, and atomic write batches
- Range deletes that cost one write, whatever the number of keys
- Snapshots, and iterators that move forward and backward
- Value compression, on by default, with a dictionary per table
- A write-ahead log, and checksums on log records, tables and metadata
- One budget for the engine's in-memory structures (256 MiB by default)
- Online checkpoints, plus tools to verify and repair a store
- A [documented on-disk format](FORMAT.md)

Keys can be up to 1 KiB and values up to 64 MiB.

## Quick start

Gluon is not on crates.io yet. Clone this repository next to your project and depend on it by path. It needs Rust 1.95 or later.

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

Gluon compared with RocksDB 11.8.1 on an Apple silicon Mac, with the data on an 8 GB RAM disk. Both engines used direct I/O and equal cache sizes. RocksDB ran without statistics. The stores have 10M keys, and the cache is 80 MiB. Throughput is in thousands of operations per second.

**Compressed**, JSON values of about 300 bytes: 1M distinct values, each used ten times. Gluon uses its default codec and table layout. RocksDB uses LZ4, and ZSTD on the last level:

| Workload | Threads | Gluon | RocksDB | Speedup |
|---|---|---:|---:|---:|
| Random reads | 8 readers | 251.8 | 236.6 | 1.06 |
| Skewed reads (YCSB C) | 8 readers | 590.0 | 477.2 | 1.24 |
| Half reads, half updates (YCSB A) | 4 readers, 1 writer | 861.9 | 711.6 | 1.21 |
| Short scans (YCSB E, no inserts) | 8 readers | 248.7 | 99.2 | 2.51 |

**Uncompressed, with a tuned layout**, 100-byte values. Gluon does not use its default table layout here:

| Workload | Threads | Gluon | RocksDB | Speedup |
|---|---|---:|---:|---:|
| Random reads | 8 readers | 245.0 | 234.4 | 1.04 |
| Skewed reads (YCSB C) | 8 readers | 648.7 | 616.3 | 1.06 |
| Half reads, half updates (YCSB A) | 4 readers, 1 writer | 859.2 | 761.4 | 1.11 |
| Half reads, half updates (YCSB A) | single | 274.6 | 228.1 | 1.21 |
| Short scans (YCSB E, no inserts) | 8 readers | 333.9 | 154.9 | 2.15 |
| Reads of missing keys | single | 2,969 | 2,098 | 1.43 |

RocksDB was better in these areas:

- **Table size:** Gluon's compressed tables were 34% larger (1,055 MB against 785.3 MB), and its uncompressed ones 4% larger.
- **Memory:** without compression, Gluon's peak memory was 9% to 17% higher on YCSB A and F, which are half updates.
- **Bytes written:** loading 10M keys, Gluon wrote 8.3 GB against 7.0 GB without compression, and 11.3 GB against 9.5 GB with it.
- **Tail latency:** on uncompressed random reads with 4 readers, the p99.9 was 41.7 µs for Gluon and 36.5 µs for RocksDB. In most other tests Gluon's was lower.

Keep in mind:

- The runs are short, and the update tests do not reach compaction.
- Random reads and YCSB C with 8 readers are limited by the RAM disk on both engines, so small leads there say little about the engines. Results on an SSD will differ.
- In both tables, Gluon had a larger memory budget than its default of 256 MiB: 326 MiB with compression and 334 MiB without.

[BENCHMARKS.md](BENCHMARKS.md) has every result, the settings and the commands.

## Durability

- **Writes are not synced by default.** Every write goes to the log before it returns, so a killed process loses no write that has returned. A power loss can lose recent writes. To prevent that, set `Options::sync_writes`, pass `sync = true` to `Db::write`, or call `Db::sync_wal`.
- **Batches are atomic.** After a crash, a batch is there in full or not at all.
- **Errors are not hidden.** After a failed write, sync, flush or compaction, the store refuses further writes with `Poisoned` until you reopen it. Reads keep working. `Db::background_error` returns the cause.
- **Damage is reported.** If the log shows that synced data was damaged, the open fails with `Corruption` instead of silently dropping it. Damage at the very end of the log can look like an interrupted write, and recovery then stops before it.
- **Full disks are planned for.** The store keeps a reserve file (256 MiB by default) whose space recovery can use to reopen the store when the disk is full.
- **Close the store.** `Db::close` syncs the log and returns any background error. Dropping a `Db` does neither.

The crash tests simulate power loss, including torn, dropped and reordered writes.

## Settings

Set options on `Options` before opening the store. The defaults are a reasonable start. These control compression and table layout, and [COMPRESSION.md](COMPRESSION.md) explains each one:

| Option | Default | Range |
|---|---|---|
| `value_layout` | `Interleaved { max_back: 4 }` | `Runs`, or `Interleaved` with `max_back` `1..=16` |
| `interleave_get_pages` | 8 | `1..=64` |
| `inline_value_max` | 1,024 | `0..=2,048` |
| `old_version_inline_max` | 0 | `0..=inline_value_max` |
| `lean_pages` | true | `bool` |
| `key_page_share` | 50 | `0..=100` |
| `compression.codec` | `Simdlz` | `None`, `Simdlz` |
| `compression.bottommost_codec` | `None` (same as `codec`) | `None`, `Some(codec)` |
| `compression.min_value_bytes` | 128 | `64..=65_536` |
| `compression.threads` | 4 | `1..=16` |

You can change any of them between opens; existing tables stay readable. Other options you may want to set:

- `memory_budget` (256 MiB, also the minimum), `block_cache_bytes` (8 MiB) and `memtable_bytes` (64 MiB). Raise the budget when you raise the others: the shares must fit, or the store opens without compression dictionaries or not at all.
- `sync_writes` (off): sync the log on every write.
- `background` (`Threads`): where flushes and compactions run. `Inline` runs them inside the write that triggers them.
- `l0_stop_trigger` (20): writes wait while level 0, the newest level, holds this many tables.
- `compaction_threads` (the number of cores, at most 4): the threads that one large compaction runs on. `compact_all` uses them. A compaction that runs by itself uses one, until level 0 holds half of `l0_stop_trigger` tables. With compression on, the default `memory_budget` of 256 MiB has room for two threads, or one if it compresses uncompressed tables; a larger one allows more. Compactions with range deletes are not split.
- `StdFs::uncached()` in place of `StdFs`: table reads bypass the operating system's file cache.

## Operations

**Backup.** `Db::checkpoint` writes a consistent copy of an open store to a new directory while reads and writes go on. On the same file system the copy shares table files through hard links, so it protects against mistakes but not against a failing disk. Run `Db::verify` on the copy before you rely on it.

**Check and repair.** `gluon-fsck` checks a store, and with `--repair` rebuilds it from what is still intact. Repair moves the original files to `lost/` and reports what was lost.

```sh
cargo run --release -p gluon-storage --bin gluon-fsck -- /path/to/store
cargo run --release -p gluon-storage --bin gluon-fsck -- /path/to/store --repair --dry-run
```

**Monitoring.** `Db::stats` does no I/O and is safe to poll. These are the signals to watch:

| Signal | Meaning | What to do |
|---|---|---|
| `Db::background_error()` is `Some` | A write, flush or compaction failed, and writes are refused | Fix the cause, then reopen the store |
| `stalls` counters grow | Writes are waiting for flushes or compactions | Write more slowly |
| `compaction_backlog_bytes` keeps growing | Compaction is falling behind | Write more slowly |
| `retention.oldest_snapshot_behind` keeps growing | A snapshot is held too long and keeps old versions on disk | Drop the snapshot |
| `retention.obsolete_table_bytes` stays above 0 | An iterator is held too long and keeps replaced files on disk | Drop the iterator |
| `Db::bad_tables()` is not empty | A compaction found damaged tables and set them aside | Run `gluon-fsck --repair` |
| `background.newer_tables` is above 0 | A newer version of Gluon wrote these tables | Open the store with that version |
| Writes or `compact_all` return `OverBudget` | Range deletes need more memory than one compaction has | Drop old snapshots and iterators and try again, or raise `memory_budget` |

`Db::memory_usage` and `Db::io_stats` give details on memory and I/O.

## Platform support

Gluon runs on Unix systems only. CI covers Linux on x86-64 and ARM64, and macOS on ARM64. The SIMD level is chosen at run time, with scalar code as the fallback.

## Limitations

**Testing**
- The SSE4.2, AVX2 and AVX-512 code is tested on real CPUs, but the speed of the AVX2 and AVX-512 code has not been measured.
- Power loss has been tested in a simulator, not on real hardware.
- Direct I/O on Linux (`O_DIRECT`) has had only light testing: in containers, and on one x86-64 machine with ext4.

**Memory**
- The budget covers the engine's own structures, not the whole process. The system allocator may keep freed memory, so resident memory can be well above it.
- A single batch larger than the memtables' share is accepted, and can exceed the budget until it is flushed.
- Repairing very large values can exceed the budget.

**Operation**
- Only one `Db` can have a store open at a time.
- There is no incremental backup. A checkpoint is always a whole copy.
- Extreme numbers of overlapping range deletes can make writes or `compact_all` return `OverBudget`. No data is lost, and reads keep working.
- `compact_all` does not always rewrite existing tables after a settings change. See [Changing settings on a store](COMPRESSION.md#changing-settings-on-a-store).
- If the manifest (the list of live tables) is lost, a repair can bring back deleted or overwritten values. The repair report then sets `leftover_risk`.
- `gluon-fsck --repair` writes tables with the default settings, so it compresses a store that was written without compression.

## Versions and compatibility

This policy applies from 1.0.0. [CHANGELOG.md](CHANGELOG.md) lists what each release changes.

- **API.** `gluon-storage` follows [semantic versioning](https://semver.org/). Items marked `#[doc(hidden)]` are not part of the public API.
- **Stores.** Every 1.x release reads stores written by any 1.x release. An older 1.x release opens a newer store unless that store uses a feature it must understand. It then returns `UnsupportedVersion` and leaves the store unchanged. [FORMAT.md](FORMAT.md#7-what-is-frozen-and-compatibility) has the exact rules.
- **Rust.** Raising the minimum supported Rust version is a minor release.

## Building and testing

```sh
cargo build --release
cargo test -p gluon-storage --release --test crash    # one test file
cargo test --workspace --release                      # everything; takes a while
```

[CONTRIBUTING.md](CONTRIBUTING.md) covers the test tools, the code rules and how to submit a change.

## License

[Apache License 2.0](LICENSE)
