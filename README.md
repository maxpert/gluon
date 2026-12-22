# Gluon

A SIMD-first key-value storage engine in Rust. The storage engine (`crates/gluon-storage`) is the foundation; a networked, distributed key-value store will be built on top of it later.

## Quick start

The crate is not on crates.io. Clone this repository and depend on it by path:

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

Writes do not sync the log by default: a power loss can lose them. Set `Options::sync_writes`, pass `sync = true` to `Db::write`, or call `Db::sync_wal`.

**Platforms:** Unix only. AVX2 and AVX-512 code has never been run, and `O_DIRECT` on Linux has run only in Docker ([known limits](CHANGELOG.md#known-limits)).

## Performance vs RocksDB

Gluon is faster than RocksDB 11.8.1 in every head-to-head cell recorded below except one tie: 10M YCSB C at 8 readers (-0.5%, inside the 2.7% pass spread). Slice 058's A/B later measured that cell at 656K against RocksDB's 628.3K. Several cells are device-bound or WAL-bound, so their ratios are thin; the notes say which.

**Setup and fairness (uncompressed tables: 1M keys, 10M keys and range delete; the compressed comparison states its own)**
- **Mac runs:** Apple M3 Pro, 36 GiB, macOS, an 8G RAM disk (1 GiB for the 1M runs). The machine was shared, with a 1-minute load average of about 2.4-4.3 across the runs.
- **Data:** 1M or 10M keys of 16 B key + 100 B value, seed 1, random order, loaded once per engine with `--settle compact`. No compression on either engine, 4 KiB blocks.
- **I/O:** direct I/O on both engines (`--uncached`, which sets `F_NOCACHE` on macOS), readahead off. Per-process RSS is recorded.
- **Cache:** the same mechanism at equal capacity. RocksDB uses HyperClockCache. Gluon's page cache is the same size. At 1M the cache is 8 MiB (or 256 MiB where the cell says so), with the entry cache off. At 10M the total is 80 MiB: Gluon uses 40 MiB of page cache and 40 MiB of entry cache, and RocksDB uses 40 MiB of block cache and 40 MiB of row cache.
- **Cells:** readers 1, 4 and 8 for `readrandom`, YCSB C and YCSB E; single-threaded YCSB A, B, D, F, `readmissing`. 600K ops per cell (300K for YCSB E at 10M).
- **Method:** runs are interleaved per cell, and every timed run has a profiled run. The Mac tables run Gluon only and compare it with stored RocksDB runs (see the notes under each table); the range-delete table ran both engines in the same session.
- **Ratio direction:** in the Mac tables `R/G` is RocksDB / Gluon throughput, so below 1.00 means Gluon is faster. The range-delete table uses R/G on ns/op, so above 1 means Gluon is faster.

### Uncompressed: 1M keys (Mac, RAM disk), K ops/s

Gluon at `dcc8b3a` (slice 055 merged), one timed run per cell. RocksDB is the median of 3 interleaved runs from `h2h-2026-12-11b`. RocksDB was not rerun.

| cell | Gluon | RocksDB | R/G |
|---|---:|---:|---:|
| readrandom r1 | 105.5 | 86.6 | 0.82 |
| readrandom r4 | 259.9 | 239.9 | 0.92 |
| readrandom r8 | 258.2 | 247.5 | 0.96 |
| YCSB C r1 | 213.4 | 145.9 | 0.68 |
| YCSB C r4 | 540.2 | 433.5 | 0.80 |
| YCSB C r8 | 541.2 | 448.1 | 0.83 |
| YCSB E r1 | 85.0 | 41.0 | 0.48 |
| YCSB E r4 | 292.6 | 137.6 | 0.47 |
| YCSB E r8 | 359.2 | 152.3 | 0.42 |
| YCSB E single | 83.3 | 40.9 | 0.49 |
| YCSB A single | 343.4 | 258.8 | 0.75 |
| YCSB B single | 230.0 | 166.4 | 0.72 |
| YCSB D single | 415.0 | 268.7 | 0.65 |
| YCSB F single | 209.0 | 157.5 | 0.75 |
| readmissing single | 6,070.7 | 2,571.6 | 0.42 |
| readrandom single, 256 MiB cache | 2,266.8 | 826.9 | 0.36 |
| YCSB A single, 256 MiB cache | 764.1 | 505.9 | 0.66 |

All rows except the last two use the 8 MiB cache. `readrandom` and YCSB C at 4 and 8 readers are device-bound (`pread` is 96-97% of profiled samples), so those ratios are the thinnest. Source: `the design notes` (timed-run columns "G now timed", "R stored", "R/G timed").

### Uncompressed: 10M keys (Mac, RAM disk), K ops/s

Gluon at `017e7c2` (slices 054 and 055), median of 3 passes. RocksDB is one stored pass from `h2h-2026-12-14-10m` on the same shape. 80 MiB cache per engine, as above.

| cell | Gluon | RocksDB | R/G |
|---|---:|---:|---:|
| readrandom r1 | 87.3 | 78.6 | 0.90 |
| readrandom r4 | 240.6 | 231.2 | 0.96 |
| readrandom r8 | 240.1 | 237.0 | 0.99 |
| YCSB C r1 | 229.9 | 192.8 | 0.84 |
| YCSB C r4 | 624.3 | 605.5 | 0.97 |
| YCSB C r8 | 625.3 | 628.3 | 1.00 |
| YCSB E r1 | 77.2 | 40.5 | 0.52 |
| YCSB E r4 | 275.2 | 138.6 | 0.50 |
| YCSB E r8 | 350.2 | 153.0 | 0.44 |
| YCSB A, 4 readers + 1 writer | 844.8 | 786.5 | 0.93 |
| YCSB A single | 261.9 | 223.9 | 0.85 |
| YCSB B single | 235.8 | 181.8 | 0.77 |
| YCSB D single | 342.8 | 236.5 | 0.69 |
| YCSB F single | 164.6 | 135.1 | 0.82 |
| readmissing single | 2,797.9 | 1,486.0 | 0.53 |

The thin cells are `readrandom` r4/r8 and YCSB C r4/r8. YCSB C r8 is a tie: 0.5% slower than RocksDB, inside the 2.7% pass spread. These cells are compulsory misses on both engines, with equal reads per op (0.360 against 0.361 for YCSB C). The device runs at 98-99% of raw `pread` (`the design notes`, PERF-9/10 closure; `staff-review-2026-12-16`), so the floor is the device, not the engine. Slice 058 (packed read staging) later measured YCSB C r8 at 656K against RocksDB's 628.3K and r4 at 652K in an A/B (`staging-058-ab-2026-12-16`); the table above predates it. Source: `the design notes`.

### Uncompressed: range delete (Mac, RAM disk, 1M)

Gluon `3c7a38d` against RocksDB 11.8.1, mean of 2 interleaved passes, 200,000 gets per reader, values in ns/op. R/G is RocksDB / Gluon, above 1 means Gluon is faster.

| cell | readers or fragments | Gluon | RocksDB | R/G |
|---|---|---|---|---|
| `get_dead` dead | r1 / r4 / r8 | 31.2 / 34.3 / 48.7 | 175.6 / 314.8 / 606.4 | 5.63 / 9.18 / 12.45 |
| `get_dead` missing | r1 / r4 / r8 | 69.4 / 74.4 / 92.2 | 164.8 / 199.7 / 460.9 | 2.37 / 2.68 / 5.00 |
| `get_live`, 2,000 tombstones | r1 / r4 / r8 | 354.2 / 379.9 / 602.1 | 1037.4 / 1148.2 / 1645.9 | 2.93 / 3.02 / 2.73 |
| `get_live0`, no tombstone | r1 / r4 / r8 | 282.1 / 311.2 / 508.5 | 761.8 / 818.9 / 1147.8 | 2.70 / 2.63 / 2.26 |
| tombstone cost (`get_live` - `get_live0`) | r1 / r4 / r8 | 72 / 69 / 94 | 276 / 329 / 498 | |
| `write` delete, `n` fragments live | 0 / 100 / 1,000 / 4,000 | 2404 / 2322 / 2576 / 2477 | 2648 / 2571 / 2635 / 2678 | 1.10 / 1.11 / 1.02 / 1.08 |
| `write` put, same WAL bytes | 0 / 100 / 1,000 / 4,000 | 1841 / 1841 / 1826 / 1779 | 1910 / 1990 / 2024 / 1944 | 1.04 / 1.08 / 1.11 / 1.09 |

What each cell counts:
- `get_dead` dead: gets of 4,096 keys under one uncompacted range tombstone over the middle half. `missing`: gets of 4,096 absent keys before any delete.
- `get_live`: cached gets of 4,096 live keys, with 1,000 gap tombstones in one L0 table and 1,000 in the memtable. `get_live0` is the same with no tombstone.
- `write`: ns per `delete_range` of a fresh disjoint gap, each its own write, with `n` fragments already in the memtable (empty store, 256 MiB memtable). `put` writes the same WAL bytes.

Caveats from the source:
- The load average was 3.4-4.0 during the passes. Read the ratios, not the absolute values.
- `write` is the thin cell (1.02-1.11x). Both engines are dominated by the per-op WAL `write`, and a delete costs about 600-700 ns more than a put on both.
- Gluon's `get` returns an owned `Vec` (1 allocation per get). The RocksDB probe uses `get_pinned_opt`, which does not copy. This favors RocksDB.
- RocksDB options: no compression, 4 KiB blocks, bloom 10, 64 MiB LRU block cache, direct reads, `sync = false`. Gluon: 64 MiB block cache, entry cache off.

Source: `the design notes`.

### Compressed: 1M records of GitHub JSON (Mac, RAM disk), ops/s

Gluon at `19a825f`, at its default value layout and codec, against RocksDB 11.8.1 with LZ4 on the upper levels and ZSTD on the bottommost. Both engines ran in the same session. Gluon had the write defaults of that commit, `l0_stop_trigger` 12 and `compression.threads` 2; the load with today's 20 and 4 follows the tables.

- **Data:** 1M records of real GitHub JSON (the `gh-all` corpus), 16 B keys, one load per store.
- **I/O and cache:** direct I/O on both engines, and the same cache size in bytes on both (8 MiB or 256 MiB).
- **Runs:** 3 paired runs. Each engine's value is its median ops/s. G/R is the median of the paired Gluon / RocksDB ratios, so above 1 means Gluon is faster. This is the opposite direction to R/G in the uncompressed Mac tables.
- **Machine:** Apple silicon, RAM disk, in use during the runs (1-minute load average 2.9 to 15.2).
- **Units:** `scanall` counts full scans of the store per second.

| cell | 8 MiB: Gluon | 8 MiB: RocksDB | 8 MiB: G/R | 256 MiB: Gluon | 256 MiB: RocksDB | 256 MiB: G/R |
|---|---:|---:|---:|---:|---:|---:|
| readrandom r1 | 80,120 | 45,077 | 1.78 | 141,975 | 50,286 | 3.03 |
| readrandom r4 | 222,941 | 168,556 | 1.33 | 512,856 | 173,606 | 3.08 |
| readrandom r8 | 221,455 | 186,319 | 1.18 | 555,339 | 203,592 | 2.73 |
| YCSB C r1 | 145,280 | 70,473 | 2.06 | 392,241 | 114,302 | 3.42 |
| YCSB C r4 | 463,654 | 251,604 | 1.84 | 1,246,981 | 456,554 | 2.78 |
| YCSB C r8 | 453,334 | 286,250 | 1.60 | 1,069,484 | 495,602 | 2.91 |
| YCSB E r1 | 19,000 | 3,358 | 5.68 | 19,777 | 4,965 | 3.96 |
| YCSB E r4 | 65,429 | 12,040 | 5.78 | 71,180 | 17,376 | 3.99 |
| YCSB E r8 | 82,994 | 12,274 | 6.31 | 88,078 | 20,677 | 4.26 |
| scanall r1 | 1.3 | 0.2 | 8.51 | 1.3 | 0.2 | 8.32 |
| scanall r4 | 4.2 | 0.6 | 7.06 | 3.7 | 0.5 | 6.90 |
| scanall r8 | 5.7 | 0.8 | 7.62 | 5.4 | 0.7 | 7.91 |

Gluon is faster in all 24 cells, by 1.18x to 8.5x.

| size and load | Gluon | RocksDB |
|---|---:|---:|
| table bytes | 628,867,072 | 606,688,858 |
| load, s | 6.0 | 4.0 |
| settle, s | 4.7 | 20.1 |
| load plus settle, s | 10.7 | 24.1 |

Gluon's tables are 1.037x the size of RocksDB's, so slightly larger. Gluon's load is slower, 6.0 s against 4.0 s. Load plus settle is shorter, 10.7 s against 24.1 s.

**The load at today's write defaults.** Gluon at `153e1e9` with `--l0-stop-trigger 20 --compression-threads 4 --gluon-background threads`, which are now the defaults, against the same RocksDB configuration. Same data, 8 MiB cache, direct I/O, medians of 4 paired loads, 1-minute load average 2.2 to 3.3. Only the load and settle were measured; the read cells above were not rerun.

| load, `153e1e9` | Gluon | RocksDB |
|---|---:|---:|
| load, s | 3.78 | 3.51 |
| settle, s | 4.50 | 18.23 |
| load plus settle, s | 8.28 | 21.74 |

Gluon's load is still slower, 1.08x RocksDB's time. Load plus settle takes 0.38x. The table bytes are the same as above.

Source: `the design notes`, read in `the design notes`. The later load: `the design notes`, read in the last section of `the design notes`.

### Baselines

- 1M Mac: `the design notes` (RocksDB column: `h2h-2026-12-11b.md`)
- 10M Mac: `the design notes` (RocksDB column: `h2h-2026-12-14-10m.md`)
- Floor analysis: `the design notes`
- Range delete: `the design notes`
- Compressed: `the design notes`

## Settings

Value compression and table layout are set in `Options`. [COMPRESSION.md](COMPRESSION.md) explains each setting, its evidence, its memory cost and how to convert a store.

[FORMAT.md](FORMAT.md) specifies every byte on disk and the 1.x compatibility promise.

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
| `compression.min_value_bytes` | 512 | `64..=65_536` |
| `compression.threads` | 4 | `1..=16` |
| `compression.decoder_contexts` | 8 | `1..=64` |

When to change them:

- Set `compression.codec` to `None` if your data does not compress or decode CPU matters more than space.
- Raise `compression.decoder_contexts` for more concurrent readers of compressed values.
- `compression.threads` is already the most that the default `memory_budget` holds with dictionaries. Raise the budget before you raise it.
- At the default `memory_budget`, `block_cache_bytes` above 9,865,180 (the default is 8 MiB) turns dictionaries off, and above 21,268,568 the open fails.
- When you raise `block_cache_bytes`, `memtable_bytes`, `compression.threads` or `compression.decoder_contexts`, raise `memory_budget` too, or the store may open without compression dictionaries or not at all.
- Leave the layout settings alone unless a measurement on your own data and device says otherwise.

Flushes and compactions run on background threads by default (`background`: `Background::Threads`). A write waits only while L0 holds `l0_stop_trigger` tables (default 20) or the memtables are full. If a background step fails, later writes return `Poisoned`, and `Db::background_error` and `Db::close` return the error itself; dropping the `Db` without `close` reports nothing. `Background::Inline` runs the work inside the write that triggers it.

Of the performance tables above, those marked "Uncompressed" were measured with no compression on either engine. The one marked "Compressed" was measured with compression on in both.

## Checkpoints

`Db::checkpoint` writes a consistent copy of an open store to a new directory while reads and writes go on:

```rust
let report = db.checkpoint(Path::new("/backup/monday"))?;
println!("{} tables, up to sequence {}", report.tables, report.last_seq);

// The copy is a store of its own. Check it before you rely on it.
let mut opts = Options::default();
opts.read_only = true;
let copy = Db::open(Arc::new(StdFs), Path::new("/backup/monday"), opts)?;
assert!(copy.verify()?.is_clean());
```

- The copy holds every write acknowledged before the call. Only a call that returned `Ok` made a checkpoint; it then survives a power loss.
- The directory must not exist, and its parent must.
- On the same file system the tables are hard links, so the call is quick and takes little space. Linked files share their bytes on disk with the store: such a checkpoint protects against mistakes, not against a failing disk. On another file system the tables are copied.
- A checkpoint does not check the tables it links or copies. `Db::verify` on the copy does.
- Restore a checkpoint as a whole. Do not mix its files with those of the store it came from.

## Monitoring

`Db::stats` says what the store has done since it was opened and what it holds now. It does no I/O and answers while writes are stalled, so you can poll it. Counts start at 0 at every open. Times are in nanoseconds.

| Watch | What it means | What to do |
|---|---|---|
| `Db::background_error()` is `Some` | The store is poisoned: a write, flush or compaction failed. Reads work; every write returns `Poisoned`. The value is the first failure, for example `NoSpace`. | Fix the cause, then close and reopen the store. |
| `stalls.*.waiting` stays 1 | A writer is stopped now, and all others queue behind it. | See the causes below. |
| `stalls.*.time_ns` grows | Writes were stopped for that long in all. `count` says how often. | See the causes below. |
| `compaction_backlog_bytes` keeps growing | Compaction does not keep up with the writes. An L0 stall follows. | Write more slowly. |
| `retention.oldest_snapshot_behind` keeps growing | A `Snapshot` is held too long. Every version it can read stays on disk, so space and compaction work grow. | Drop the snapshot. If `compact_all` already ran while it was held, write a key before calling `compact_all` again: a store in one level is left as it is. |
| Every write returns `OverBudget`, naming the range tombstones of L0 | The range deletes in L0 (or in one deeper table) are more than one compaction can hold in memory, and moving tables down did not help. Nothing is lost and reads work. It takes a small `memory_budget` or `metadata_limit`, very long keys, or overlapping range deletes with a `Snapshot` held. | Drop old snapshots and any long-lived iterators, then write again or call `compact_all`. If it stays, open the store with a larger `memory_budget`. |
| `compact_all` returns `OverBudget` | Two tables, or those of L0, hold range deletes that one compaction cannot merge in its memory, usually the same keys deleted many times over many other range deletes while a `Snapshot` is held. Nothing is lost, and the data stays in more than one level. | Drop old snapshots, then call `compact_all` again. If none is held, open the store with a larger `memory_budget`. |
| `retention.obsolete_table_bytes` stays above 0 | An iterator is held too long. It keeps files that a compaction has already replaced. | Drop the iterator. |
| `Db::bad_tables()` is not empty | A compaction found these tables damaged and set them aside. | Run `gluon-fsck --repair`. |
| `background.newer_tables` is above 0 | A newer version of Gluon wrote these tables. They are not damaged, but this version cannot compact them. | Open the store with the newer version. |
| `write_amplification()` | Bytes written to the log and the tables for each byte you wrote. Read it over a long run. | |

The stall causes:

- `l0_stop`: L0 holds `l0_stop_trigger` tables. Compaction is behind.
- `sealed_memtables`: `max_imms` memtables wait for their flush. Flushes are behind.
- `memtable_bytes`: the write does not fit the memtables' share of the memory budget until a flush ends.
- `inline_work`: with `Background::Inline` only, a write that ran a flush or a compaction itself.

The writers that queue behind the stopped one are not counted.

`ops` counts puts, deletes, range deletes, batches and the bytes you wrote. Gets and iterators are counted only with `Options::count_reads`, and are `None` without it. It is off by default because it is not free: with one reader and every get served from the cache, a get of a skewed key set went from 353 to 357 ns (1.2%). In the other three cells measured (uniform keys, or 8 readers) the cost was between 0.02% and 0.53%.

`background` has the count, bytes and time of flushes, and of compactions by output level; `levels` has the tables and bytes of each level. Two more calls: `Db::memory_usage` for the memory budget, and `Db::io_stats` for the I/O.

## Durability compared with RocksDB

Each row states what each engine does, with sources. RocksDB values are the 11.8.1 defaults, the version used in the head-to-head. Gluon paths are under `crates/gluon-storage/` unless they start with `docs/` or name a root file. Where the two engines have an equivalent mechanism, the row says "Both".

| Property | Gluon | RocksDB default | Sources |
|---|---|---|---|
| Damaged WAL record | Each record carries `synced_end` (how far a completed sync had made the segment durable) and a seeded `head_check`. A bad record that a later verified record proves synced fails the open with `Corruption` (`paranoid_checks`, default true). A bad record that no later record proves synced is read as a torn tail: recovery keeps what precedes it. With `paranoid_checks` off, the damaged segment is copied to `lost/`. | `wal_recovery_mode = kPointInTimeRecovery`: WAL replay stops at the first inconsistency, and the DB opens at that point. `kTolerateCorruptedTailRecords` accepts only an incomplete last record. `kAbsoluteConsistency` accepts no corruption. | Gluon: `src/wal.rs` (format and "Damage, by proof" docs, `Chain::tail_damaged`); `src/db.rs` (`Options::paranoid_checks`, `tail_damage`); `tests/durability_audit_f3.rs` (`v2_rot_in_a_covered_record_is_corruption`, `v2_rot_after_the_last_proven_sync_reads_as_a_tear`); `the design notes`. RocksDB: [`WALRecoveryMode`](https://github.com/facebook/rocksdb/blob/v11.8.1/include/rocksdb/options.h#L411-L447), [default](https://github.com/facebook/rocksdb/blob/v11.8.1/include/rocksdb/options.h#L1478-L1480) |
| Missing WAL file | Each segment header names its predecessor and where its records end. A missing segment on the chain fails the open with `Corruption`, and so does no segment at all while the manifest's last sequence is above 0. | `track_and_verify_wals_in_manifest = false` (when on, it tracks only closed, synced WALs) and `track_and_verify_wals = false` (experimental). | Gluon: `src/wal.rs` (segment header, "Recovery" doc); `tests/wal_crash.rs` (`missing_segment_on_the_chain_is_corruption`); `tests/durability_audit_f2.rs` (`f2b_manifest_last_seq_without_any_wal_segment_refuses`). RocksDB: [options.h](https://github.com/facebook/rocksdb/blob/v11.8.1/include/rocksdb/options.h#L655-L691) |
| Table files the manifest does not reference, at open | Open deletes only the tables that a recovered `RemoveTable` edit names, after the new manifest is durable, and the `build-*.gtb` files of interrupted flushes and compactions, which no manifest ever named. Every other unreferenced table is moved to `<dir>/lost/`; a process kill leaves one only between a step's first rename and its manifest edit. Nothing in `lost/` is deleted or changed. | Open calls `DeleteObsoleteFiles()` with a full directory scan. A table file that is not in the live version, and is numbered below `min_pending_output`, is deleted (files on its quarantine list are skipped). | Gluon: `src/db.rs` (`Db::open` steps 8 and 9, `Db::lost_files`); `tests/store_safety_lost_found.rs` (`unreferenced_tables_are_moved_to_lost_found_sim`, `compaction_cut_before_its_edit_moves_the_outputs`, `guard_lost_found_content_is_never_touched`), `tests/open_cleanup_build.rs`; slice 026; DUR-2 in `the design notes`. RocksDB: [`DBImpl::Open`](https://github.com/facebook/rocksdb/blob/v11.8.1/db/db_impl/db_impl_open.cc#L2930-L2932), [`PurgeObsoleteFiles`](https://github.com/facebook/rocksdb/blob/v11.8.1/db/db_impl/db_impl_files.cc#L673-L686) |
| A table file swapped in from another store, an old backup or another table | Both. The manifest starts with an `Identity` record (the store's uuid), and each table entry carries a per-table nonce. A table's footer must match the manifest's object id, nonce, store uuid and shard, and page checksums are seeded by the object. | Both. The DB id is in the MANIFEST (`write_dbid_to_manifest = true`). Each SST's unique id is checked against the MANIFEST when the file is opened (`verify_sst_unique_id_in_manifest = true`). `format_version = 7`; since version 6, data misplaced within or between files fails its checksum as random corruption would. | Gluon: `src/manifest.rs` (`Identity`, tag 7 `AddTable2`); `src/table2.rs` (`parse_footer_with`); `tests/g3b_hostile.rs`; slice 039; DUR-13. RocksDB: [DB id](https://github.com/facebook/rocksdb/blob/v11.8.1/include/rocksdb/options.h#L1602-L1613), [unique id](https://github.com/facebook/rocksdb/blob/v11.8.1/include/rocksdb/options.h#L693-L711), [`format_version`](https://github.com/facebook/rocksdb/blob/v11.8.1/include/rocksdb/table.h#L724-L739) |
| A failed write or sync | Any I/O error on the write, flush or compaction path poisons the store: every later write, flush, compaction and `sync_wal` returns `Poisoned` until the store is reopened. Reads keep working. After a failed sync the WAL writer refuses every later call. Reopen recovers from what is on disk, and rewrites the recovered WAL tail into a fresh file instead of syncing it again. | A write failure sets a background error and stops writes (`paranoid_checks = true`). Retryable or file-scope I/O errors, other than out of space, are retried in the same process: `max_bgerror_resume_count = INT_MAX`, `bgerror_resume_retry_interval` = 1 s. `DB::Resume()` resumes by hand. | Gluon: `src/db.rs` (module doc, `Core::poison`); `src/wal.rs` ("Durability" doc, `WalWriter`, `seal_recovered`); `tests/manifest_roll_crash.rs` (`failure_at_every_roll_step_poisons`). RocksDB: [`ErrorHandler::SetBGError`](https://github.com/facebook/rocksdb/blob/v11.8.1/db/error_handler.cc#L413-L532), [`paranoid_checks`](https://github.com/facebook/rocksdb/blob/v11.8.1/include/rocksdb/options.h#L603-L625), [resume options](https://github.com/facebook/rocksdb/blob/v11.8.1/include/rocksdb/options.h#L1699-L1714), [`DB::Resume`](https://github.com/facebook/rocksdb/blob/v11.8.1/include/rocksdb/db.h#L376) |
| A full disk | A read-write open keeps `<dir>/RESERVE`, a file of zeros of `2 × wal_segment_bytes + 2 × memtable_bytes` (256 MiB at the defaults). A running store that runs out of space poisons: the write that hits it returns `NoSpace`, and if it was a background flush or compaction, later writes return `Poisoned` and `close` returns `NoSpace`. An open that runs out of space removes `RESERVE` and runs once more, so it has room to replay the WAL and flush. | Out of space in a flush or a write is a hard background error, in a compaction a soft one. Automatic recovery from it needs an `SstFileManager`, which polls for free space; the default is none (`sst_file_manager = nullptr`). | Gluon: `src/db.rs` (`Options::reserve_bytes`, `reserve_size`); `tests/full_disk_reserve.rs` (`full_disk_with_a_reserve_reopens_after_a_crash`); `tests/full_disk_errors.rs` (`a_write_on_a_full_disk_fails_with_no_space_then_poisons`); slice 032. RocksDB: [severity map](https://github.com/facebook/rocksdb/blob/v11.8.1/db/error_handler.cc#L22-L60), [`OverrideNoSpaceError`](https://github.com/facebook/rocksdb/blob/v11.8.1/db/error_handler.cc#L559-L598), [`sst_file_manager`](https://github.com/facebook/rocksdb/blob/v11.8.1/include/rocksdb/options.h#L745-L750) |
| Write ordering | Both. A write with `sync_writes` is acknowledged after its WAL bytes are synced. A new file's directory entry is synced. A table is deleted only after the synced manifest edit that drops it. | Both. `WriteOptions::sync` (default false) syncs the WAL before the write completes. A flush fsyncs the output directory after its new files are synced. A table file is deleted only once it is not in the live version. | Gluon: `src/db.rs` (module doc, `Options::sync_writes`). RocksDB: [`WriteOptions::sync`](https://github.com/facebook/rocksdb/blob/v11.8.1/include/rocksdb/options.h#L2509-L2526), [flush directory fsync](https://github.com/facebook/rocksdb/blob/v11.8.1/db/db_impl/db_impl_compaction_flush.cc#L771-L787), [`PurgeObsoleteFiles`](https://github.com/facebook/rocksdb/blob/v11.8.1/db/db_impl/db_impl_files.cc#L673-L686) |
| Crash testing | Both. `SimFs` simulates power loss: unsynced writes dropped or torn per sector or page, directory operations reordered, lost regions read as stale bytes, pages evicted after a failed sync. The `tests/*_crash.rs` suites check that no acknowledged write is lost; each merge runs them at 200 seeds. | Both. `db_stress` crash tests, with `FaultInjectionTestFS`, which drops unsynced file data and deletes files created after the last directory sync. | Gluon: `src/fs/sim.rs` (module doc); `tests/crash.rs`; `the design notes` (merge checks). RocksDB: [`FaultInjectionTestFS`](https://github.com/facebook/rocksdb/blob/v11.8.1/utilities/fault_injection_fs.h#L408-L582), [Stress test wiki](https://github.com/facebook/rocksdb/wiki/Stress-test) |

**Not yet:**
- No power-loss validation on real hardware. `SimFs` models fsync, rename and directory sync, but nobody has checked them on a real file system (LNX-3).
- `O_DIRECT` has run only in Docker (LNX-2).
- No incremental backup (OPS-5): a checkpoint is always a whole copy. RocksDB has [`BackupEngine`](https://github.com/facebook/rocksdb/blob/v11.8.1/include/rocksdb/utilities/backup_engine.h).

## Versions and compatibility

No release has been made yet. This policy applies from 1.0.0. [CHANGELOG.md](CHANGELOG.md) lists what each release changes.

- **Public API.** The API of the `gluon-storage` crate follows [semantic versioning](https://semver.org/). Items marked `#[doc(hidden)]` are not part of it. `Options`, `IterOptions` and `Error` are `#[non_exhaustive]`, so a minor release can add fields and variants to them.
- **Stores.** Every 1.x reads every store written by any 1.x. An older 1.x opens a store written by a newer one until the store uses a newer format feature that the older one must understand. It then refuses with `UnsupportedVersion` and does not change the store.
- **New formats.** The reader for a new format ships one release before its writer is switched on. [FORMAT.md, section 7](FORMAT.md#7-what-is-frozen-and-compatibility) has the exact rules.
- **Rust version.** The minimum supported Rust version is the `rust-version` in [Cargo.toml](Cargo.toml). Raising it is a minor release.
