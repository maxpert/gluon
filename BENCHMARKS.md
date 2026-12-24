# Benchmarks

Gluon compared with RocksDB 11.8.1 on an Apple silicon Mac, with all data on an 8 GB RAM disk. Results on your hardware will differ.

- [Uncompressed values](#uncompressed-values)
- [Compressed values](#compressed-values)
- [Where RocksDB is better](#where-rocksdb-is-better)
- [Loads](#loads)
- [Setup](#setup)
- [Workloads](#workloads)
- [Reproducing the results](#reproducing-the-results)

Gluon had the higher throughput in every test in the first two tables. The lead goes from 4% to 3.6 times. RocksDB's tables were smaller in all four stores. It also wrote less in most tests that write, and used less memory or had lower tail latency in some. See [Where RocksDB is better](#where-rocksdb-is-better).

How to read the tables:

- Throughput is in **thousands of operations per second**, and is the median of the runs.
- The engines ran in pairs, one after the other, in changing order. **Speedup** is the median of the ratios of the pairs, so it can differ slightly from the ratio of the two columns. Above 1 means Gluon is faster.
- [Workloads](#workloads) explains the tests and the "Threads" column.

## Uncompressed values

16-byte keys and 100-byte values. Gluon does not use its default settings here. See [Setup](#setup).

| Keys | Cache | Workload | Threads | Gluon | RocksDB | Speedup | Lowest to highest pair | Pairs |
|---|---|---|---|---:|---:|---:|---:|---:|
| 10M | 80 MiB | Random reads | 1 reader | 88.8 | 79.7 | 1.11 | 1.11 to 1.12 | 5 |
| 10M | 80 MiB | Random reads | 4 readers | 242.0 | 228.1 | 1.06 | 1.05 to 1.07 | 5 |
| 10M | 80 MiB | Random reads | 8 readers | 245.0 | 234.4 | 1.04 | 1.04 to 1.06 | 5 |
| 10M | 80 MiB | YCSB C | 1 reader | 227.5 | 196.4 | 1.16 | 1.14 to 1.16 | 5 |
| 10M | 80 MiB | YCSB C | 4 readers | 643.6 | 601.2 | 1.07 | 1.06 to 1.09 | 5 |
| 10M | 80 MiB | YCSB C | 8 readers | 648.7 | 616.3 | 1.06 | 1.04 to 1.07 | 5 |
| 10M | 80 MiB | YCSB A | 4 readers, 1 writer | 859.2 | 761.4 | 1.11 | 1.04 to 1.17 | 5 |
| 10M | 80 MiB | YCSB A | single | 274.6 | 228.1 | 1.21 | 1.20 to 1.21 | 5 |
| 10M | 80 MiB | YCSB B | single | 235.2 | 184.1 | 1.28 | 1.27 to 1.28 | 3 |
| 10M | 80 MiB | YCSB D | single | 342.2 | 241.5 | 1.41 | 1.41 to 1.42 | 3 |
| 10M | 80 MiB | YCSB F | single | 167.5 | 136.1 | 1.23 | 1.23 to 1.23 | 3 |
| 10M | 80 MiB | YCSB E, scans only | 8 readers | 333.9 | 154.9 | 2.15 | 1.99 to 2.17 | 3 |
| 10M | 80 MiB | Reads of missing keys | single | 2,969 | 2,098 | 1.43 | 1.42 to 1.43 | 3 |
| 1M | 8 MiB | Random reads | 1 reader | 102.2 | 88.2 | 1.16 | 1.16 to 1.16 | 3 |
| 1M | 8 MiB | Random reads | 4 readers | 254.5 | 238.7 | 1.07 | 1.06 to 1.09 | 5 |
| 1M | 8 MiB | Random reads | 8 readers | 253.8 | 244.2 | 1.04 | 1.04 to 1.04 | 5 |
| 1M | 8 MiB | YCSB C | 1 reader | 205.5 | 150.5 | 1.37 | 1.37 to 1.38 | 3 |
| 1M | 8 MiB | YCSB C | 4 readers | 533.4 | 428.7 | 1.23 | 1.23 to 1.26 | 3 |
| 1M | 8 MiB | YCSB C | 8 readers | 532.0 | 440.9 | 1.21 | 1.20 to 1.21 | 3 |
| 1M | 8 MiB | YCSB A | single | 334.4 | 265.6 | 1.25 | 1.25 to 1.26 | 3 |
| 1M | 8 MiB | YCSB E, scans only | 8 readers | 343.0 | 153.8 | 2.26 | 2.18 to 2.29 | 3 |
| 1M | 256 MiB | Random reads | single | 2,101 | 905.3 | 2.32 | 2.30 to 2.32 | 3 |

Random reads and YCSB C with 4 or 8 readers are limited by the RAM disk on both engines, so small leads there say little about the engines.

## Compressed values

GitHub event records (JSON) from [GH Archive](https://www.gharchive.org/), with 16-byte keys. The 1M-key store holds whole records of about 2.8 KB. The 10M-key store holds records of about 300 bytes, with a few fields of each event. It has 1M distinct values, each used ten times. Copies are 1M keys apart, further than one table of the compacted store reaches, so neither engine gains from them.

Gluon uses its default codec and table layout. RocksDB uses LZ4, and ZSTD on the last level, without a dictionary.

| Keys | Cache | Workload | Threads | Gluon | RocksDB | Speedup | Lowest to highest pair | Pairs |
|---|---|---|---|---:|---:|---:|---:|---:|
| 10M | 80 MiB | Random reads | 8 readers | 251.8 | 236.6 | 1.06 | 1.06 to 1.07 | 5 |
| 10M | 80 MiB | YCSB C | 8 readers | 590.0 | 477.2 | 1.24 | 1.24 to 1.24 | 3 |
| 10M | 80 MiB | YCSB A | 4 readers, 1 writer | 861.9 | 711.6 | 1.21 | 1.19 to 1.23 | 5 |
| 10M | 80 MiB | Random reads | 1 reader | 85.5 | 59.2 | 1.45 | 1.44 to 1.45 | 3 |
| 10M | 80 MiB | YCSB C | 1 reader | 174.6 | 112.5 | 1.55 | 1.55 to 1.57 | 3 |
| 10M | 80 MiB | YCSB E, scans only | 8 readers | 248.7 | 99.2 | 2.51 | 2.51 to 2.52 | 3 |
| 10M | 256 MiB | YCSB C | 8 readers | 857.5 | 591.6 | 1.45 | 1.45 to 1.46 | 3 |
| 10M | 256 MiB | Random reads | 8 readers | 308.9 | 249.9 | 1.23 | 1.23 to 1.24 | 3 |
| 1M | 8 MiB | Random reads | 8 readers | 238.7 | 224.9 | 1.06 | 1.05 to 1.06 | 5 |
| 1M | 8 MiB | YCSB C | 8 readers | 498.1 | 366.3 | 1.36 | 1.36 to 1.37 | 3 |
| 1M | 256 MiB | YCSB C | 8 readers | 2,509 | 696.9 | 3.60 | 3.50 to 3.64 | 3 |

The same holds here, except with 1M keys and the 256 MiB cache.

## Where RocksDB is better

**Table size.** After a full compaction, Gluon's tables were larger in all four stores:

| Keys | Values | Gluon, MB | RocksDB, MB | Gluon larger by |
|---|---|---:|---:|---:|
| 10M | Compressed, about 300 bytes | 1,055 | 785.3 | 34% |
| 1M | Compressed, about 2.8 KB | 608.7 | 606.7 | 0.3% |
| 10M | Uncompressed | 1,302 | 1,246 | 4% |
| 1M | Uncompressed | 130.2 | 124.6 | 4% |

**Peak memory without compression.** Gluon used 9% to 17% more memory on YCSB A and F, which are half updates, and 11% more in the read test with a 256 MiB cache. These are peak memory footprints in MiB:

| Keys | Cache | Workload | Threads | Gluon | RocksDB |
|---|---|---|---|---:|---:|
| 10M | 80 MiB | YCSB A | single | 178.7 | 153.0 |
| 10M | 80 MiB | YCSB A | 4 readers, 1 writer | 259.8 | 235.2 |
| 10M | 80 MiB | YCSB F | single | 185.6 | 170.0 |
| 1M | 8 MiB | YCSB A | single | 47.5 | 42.8 |
| 1M | 256 MiB | Random reads | single | 148.5 | 133.3 |

In the other uncompressed tests Gluon's footprint was smaller. With compression it was smaller or about equal. On YCSB A with compression, Gluon's peak resident memory was higher: 463.6 MiB against 452.3 MiB.

**Bytes written.** Gluon wrote more in three of the four loads, and in every other test that writes. In MB for the whole run:

| Keys | Values | Test | Gluon | RocksDB |
|---|---|---|---:|---:|
| 10M | Uncompressed | Load | 8,346 | 6,961 |
| 1M | Uncompressed | Load | 693.7 | 387.3 |
| 10M | Compressed | Load | 11,321 | 9,480 |
| 1M | Compressed | Load | 6,097 | 6,587 |
| 10M | Uncompressed | YCSB A, single | 49.5 | 41.5 |
| 10M | Uncompressed | YCSB A, 4 readers, 1 writer | 49.5 | 41.4 |
| 10M | Uncompressed | YCSB F, single | 49.5 | 41.5 |
| 10M | Uncompressed | YCSB B, single | 5.25 | 4.26 |
| 10M | Uncompressed | YCSB D, single | 5.33 | 4.24 |
| 1M | Uncompressed | YCSB A, single | 24.9 | 20.7 |
| 10M | Compressed | YCSB A, 4 readers, 1 writer | 235.6 | 215.0 |

Gluon's load figures include 268 MB for its reserve file, created once per store. The RAM disk's file system (HFS+) writes it out; APFS, ext4 and XFS only allocate it.

**Tail latency.** RocksDB was level or better on the slowest uncompressed random reads at 10M keys with several readers. In microseconds:

| Threads | Percentile | Gluon | RocksDB | Speedup | Lowest to highest pair |
|---|---|---:|---:|---:|---:|
| 4 readers | p99 | 23.1 | 22.1 | 1.00 | 0.85 to 1.07 |
| 4 readers | p99.9 | 41.7 | 36.5 | 0.99 | 0.76 to 1.13 |
| 8 readers | p99 | 41.5 | 44.3 | 0.99 | 0.91 to 1.30 |
| 8 readers | p99.9 | 68.1 | 76.3 | 0.93 | 0.77 to 1.48 |

These figures vary a lot between pairs. With 8 readers, Gluon has the lower medians but lost most of the pairs. In the other tests Gluon's median p99 and p99.9 were lower, though it lost one or two pairs in some of them.

## Loads

Keys are loaded in random order, then the store is flushed and fully compacted. "Settle" is the time for that last step. RocksDB splits a compaction over several threads only when subcompactions are turned on. Its fastest 10M load used 4 of them. The cache was 80 MiB for the uncompressed 10M loads and 8 MiB for the others.

| Keys | Values | Engine | Runs | Load, s | Settle, s | Total, s | Peak memory, MiB |
|---|---|---|---:|---:|---:|---:|---:|
| 10M | Uncompressed | Gluon | 2 | 20.1 | 0.73 | 20.9 | 163.4 |
| 10M | Uncompressed | RocksDB, 4 subcompactions | 2 | 25.4 | 0.80 | 26.2 | 228.7 |
| 10M | Uncompressed | RocksDB, no subcompactions | 2 | 25.6 | 3.11 | 28.7 | 199.1 |
| 1M | Uncompressed | Gluon | 1 | 2.01 | 0.24 | 2.25 | 92.2 |
| 1M | Uncompressed | RocksDB, no subcompactions | 1 | 2.57 | 0.21 | 2.78 | 101.3 |
| 10M | Compressed | Gluon | 2 | 21.4 | 2.30 | 23.7 | 182.7 |
| 10M | Compressed | RocksDB, 4 subcompactions | 2 | 27.7 | 6.72 | 34.4 | 259.3 |
| 1M | Compressed | Gluon | 1 | 2.95 | 0.84 | 3.79 | 164.3 |
| 1M | Compressed | RocksDB, 4 subcompactions | 1 | 3.49 | 3.91 | 7.39 | 234.5 |

Against RocksDB with 4 subcompactions, Gluon's total for 10M keys is 1.25 times as fast without compression and 1.45 times with it. Each figure rests on one or two runs.

## Setup

| | |
|---|---|
| Date | December 24, 2026 |
| Machine | Apple silicon Mac, 12 cores, 36 GiB of memory, macOS |
| Storage | 8 GB RAM disk, HFS+ |
| Gluon | Commit `aab8b39c` |
| RocksDB | 11.8.1, through the `rocksdb` crate 0.25.0 |
| File cache | Bypassed on both engines (direct I/O; `F_NOCACHE` on macOS) |
| Log | Not synced on each write, on both engines |
| Pairs | 3 or 5 per test |
| Length of a timed run | 0.7 to 7.6 seconds |

In the tests with updates no compaction ran, and without compression no flush either, so they do not show sustained writing.

**Both engines** use 4 KiB blocks, 64 MiB memtables, 64 MiB tables, a 256 MiB first level and a level multiplier of 10. Every store is fully compacted before the tests. Each test starts with an untimed warm-up. A test that writes starts from a fresh copy of the store.

**Cache.** Both engines have the same cache capacity. In the uncompressed tests with 10M keys, half of the 80 MiB is for blocks and half for single entries (Gluon's entry cache, RocksDB's row cache). In all other tests it is all block cache. With compression, Gluon's cache holds compressed values and RocksDB's holds uncompressed blocks.

**Indexes and filters.** RocksDB's are held outside the cache size. Gluon's are too, except in the compressed tests with 10M keys. There, those of 7 of the store's 18 tables fitted in the memory budget outside the cache, and the others were read through the cache.

**RocksDB** runs without statistics, and with its default readahead and perf level. These settings also matter:

- `HyperClockCache` for blocks, and an LRU row cache where one is used
- a Bloom filter with 10 bits per key (Gluon's filter has 11)
- static level sizes (`level_compaction_dynamic_level_bytes = false`), which is not its default
- up to 6 background jobs

Its other options are in [`rocksdb_engine.rs`](crates/gluon-bench/src/rocksdb_engine.rs).

**Gluon, uncompressed.** These tests use another table layout than the default. These are the `gluon-bench` flags:

```text
--codec none --value-layout runs --inline-value-max 512 --lean-pages off
--key-page-share 100 --l0-stop-trigger 12
```

The tests with 10M keys and an 80 MiB cache also use `--entry-cache-share 50`. Gluon was not tested with its default layout on uncompressed values.

**Gluon, compressed.** All options keep their defaults, except the cache size and the memory budget.

**Gluon's memory budget.** The default is 256 MiB. `gluon-bench` raises it when a larger cache does not fit:

| Values | Keys | Cache | Budget | Set by |
|---|---|---|---:|---|
| Uncompressed | 10M | 80 MiB | 334 MiB | `--memory-budget 350099632` |
| Uncompressed | 1M | 256 MiB | 478 MiB | `gluon-bench` |
| Compressed | 10M | 80 MiB | 326 MiB | `gluon-bench` |
| Compressed | 1M and 10M | 256 MiB | 502 MiB | `gluon-bench` |
| All other runs and loads | | | 256 MiB | Default |

**Other programs.** Other programs kept running. In 12 of the 172 uncompressed runs, they and the RAM disk used more than two cores.

## Workloads

| Name | Operations | Key choice |
|---|---|---|
| Random reads | Gets of existing keys | Uniform |
| Reads of missing keys | Gets of keys that do not exist | Uniform |
| YCSB A | 50% gets, 50% updates | Zipfian |
| YCSB B | 95% gets, 5% updates | Zipfian |
| YCSB C | Gets only | Zipfian |
| YCSB D | 95% gets of recent keys, 5% inserts | Latest |
| YCSB E | 95% scans of up to 100 entries, 5% inserts | Zipfian |
| YCSB F | 50% gets, 50% read-modify-writes | Zipfian |

"Zipfian" means a few keys get most of the requests (exponent 0.99). "Single" is one thread running the whole mix. "N readers" is N threads sharing the reads. The writes of the mix are left out unless a writer is listed, so YCSB E with N readers is scans only. YCSB A with a writer counts reads and writes together.

**Keys** are consecutive even numbers, stored as 8 bytes in big-endian order and padded with zeros to 16 bytes. The missing keys are the odd numbers between them.

## Reproducing the results

Building with RocksDB needs a C++ compiler and libclang, and takes several minutes:

```sh
cargo build --release -p gluon-bench --features rocksdb
```

Use a directory on the storage you want to test. These commands (for `bash`) load both engines with 10M uncompressed keys and run YCSB C with 8 readers:

```bash
dir=/path/to/bench
bench=target/release/gluon-bench
gluon="--uncached --codec none --value-layout runs --inline-value-max 512 --lean-pages off
  --key-page-share 100 --l0-stop-trigger 12 --block-cache 80M --memory-budget 350099632"
rocks="--engine rocksdb --uncached --rocks-default-readahead"

$bench load --dir $dir/gluon --keys 10000000 --order random --settle compact $gluon
$bench load --dir $dir/rocks --keys 10000000 --order random --settle compact $rocks --block-cache 80M

$bench run ycsb-c --dir $dir/gluon --ops 600000 --readers 8 --warmup-scan $gluon --entry-cache-share 50
$bench run ycsb-c --dir $dir/rocks --ops 600000 --readers 8 --warmup-scan $rocks \
  --block-cache 40M --rocks-row-cache 40M
```

For the other uncompressed results:

- **Workloads:** `readrandom`, `readmissing`, and `ycsb-a` to `ycsb-f`. Add `--dist uniform` for `readrandom` and `readmissing`.
- **Threads:** leave out `--readers` for the "single" rows. Use `--readers 4 --writers 1` for the row with a writer.
- **Writes change the store.** Start each run of a workload that writes from a fresh copy of the loaded directory.
- **File cache:** a fresh copy is still in the system's file cache, and macOS can serve direct reads from there. Empty that cache before the run, for example with `sync && sudo purge` on macOS.
- **1M keys:** load with `--keys 1000000`. Use `--block-cache 8M` for both engines, or `256M` for the test with the large cache. Leave out `--memory-budget`, `--entry-cache-share` and `--rocks-row-cache`.
- **Operations at 10M keys:** 600,000, but 300,000 for YCSB E and 4,000,000 for missing keys.
- **Operations at 1M keys:** 600,000, but 450,000 for YCSB E, 300,000 for YCSB A and 2,400,000 with the 256 MiB cache.

`gluon-bench help` lists every option, and `scripts/profile` records a CPU profile of a run.

### What you cannot reproduce

The published results come from a modified `gluon-bench`. The one in this repository always collects RocksDB's statistics, which changed its throughput by about 3% or less in three tests that ran both ways. It also has no option for RocksDB's subcompactions, so the loads with 4 of them cannot be repeated. The same goes for all compressed results: this version generates random values instead of reading JSON files, and builds RocksDB without LZ4 and ZSTD. The JSON files and the raw logs are not published.
