# Benchmarks

Gluon compared with RocksDB 11.8.1 on an Apple silicon Mac, with all data on an 8 GB RAM disk. Results on your hardware will differ.

- [Uncompressed values](#uncompressed-values)
- [Compressed values](#compressed-values)
- [Where RocksDB is better](#where-rocksdb-is-better)
- [Loads](#loads)
- [Setup](#setup)
- [Workloads](#workloads)
- [Range deletes](#range-deletes)
- [Reproducing the results](#reproducing-the-results)

Gluon had the higher throughput in every test in the first two tables. The lead goes from 4% to 3.6 times. RocksDB is better on peak memory, bytes written and tail latency in some tests, and on table size. Those results are in [Where RocksDB is better](#where-rocksdb-is-better).

How to read the tables:

- Throughput is in **thousands of operations per second**, and is the median of the runs.
- The engines ran in pairs, one after the other, in changing order. **Speedup** is the median of the ratios of the pairs, so it can differ slightly from the ratio of the two columns. Above 1 means Gluon is faster.
- "Single" is one thread that runs the whole mix. "8 readers" is eight threads that share the reads. See [Workloads](#workloads).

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

Uniform random reads with 8 readers are limited by the RAM disk on both engines, so these rows say little about the engines themselves.

## Compressed values

GitHub event records (JSON) from [GH Archive](https://www.gharchive.org/), with 16-byte keys. The 1M-key store holds whole records of about 2.8 KB. The 10M-key store holds records of about 300 bytes, with a few fields of each event. It has 1M distinct values, each used ten times.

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

Random reads with 8 readers and the smaller caches are again limited by the RAM disk.

## Where RocksDB is better

**Peak memory without compression.** Gluon used 9% to 17% more memory on YCSB A and F, which are half updates, and 11% more in the read test with a 256 MiB cache. These are peak memory footprints in MiB:

| Keys | Cache | Workload | Threads | Gluon | RocksDB |
|---|---|---|---|---:|---:|
| 10M | 80 MiB | YCSB A | single | 178.7 | 153.0 |
| 10M | 80 MiB | YCSB A | 4 readers, 1 writer | 259.8 | 235.2 |
| 10M | 80 MiB | YCSB F | single | 185.6 | 170.0 |
| 1M | 8 MiB | YCSB A | single | 47.5 | 42.8 |
| 1M | 256 MiB | Random reads | single | 148.5 | 133.3 |

In the other uncompressed tests Gluon's footprint was smaller. With compression it was smaller or about equal. On YCSB A with compression, Gluon's peak resident memory was higher: 463.6 MiB against 452.3 MiB.

**Bytes written.** Gluon wrote more in three of the four loads, and in the tests with updates. In MB for the whole run:

| Keys | Values | Test | Gluon | RocksDB |
|---|---|---|---:|---:|
| 10M | Uncompressed | Load | 8,346 | 6,961 |
| 1M | Uncompressed | Load | 693.7 | 387.3 |
| 10M | Compressed | Load | 11,321 | 9,480 |
| 1M | Compressed | Load | 6,097 | 6,587 |
| 10M | Uncompressed | YCSB A, single | 49.5 | 41.5 |
| 10M | Uncompressed | YCSB A, 4 readers, 1 writer | 49.5 | 41.4 |
| 10M | Uncompressed | YCSB F, single | 49.5 | 41.5 |
| 1M | Uncompressed | YCSB A, single | 24.9 | 20.7 |
| 10M | Compressed | YCSB A, 4 readers, 1 writer | 235.6 | 215.0 |

Gluon's figures for loads include a 256 MiB reserve file, which it creates once per store.

**Tail latency.** RocksDB was level or better on the slowest uncompressed random reads at 10M keys with several readers. In microseconds:

| Threads | Percentile | Gluon | RocksDB | Speedup | Lowest to highest pair |
|---|---|---:|---:|---:|---:|
| 4 readers | p99 | 23.1 | 22.1 | 1.00 | 0.85 to 1.07 |
| 4 readers | p99.9 | 41.7 | 36.5 | 0.99 | 0.76 to 1.13 |
| 8 readers | p99 | 41.5 | 44.3 | 0.99 | 0.91 to 1.30 |
| 8 readers | p99.9 | 68.1 | 76.3 | 0.93 | 0.77 to 1.48 |

These figures vary a lot between pairs. With 8 readers, Gluon has the lower medians but lost most of the pairs. In the other tests Gluon's median p99 and p99.9 were lower, though it lost single pairs in some of them.

**Table size.** After a full compaction, Gluon's tables were larger:

| Keys | Values | Gluon, MB | RocksDB, MB |
|---|---|---:|---:|
| 10M | Uncompressed | 1,302 | 1,246 |
| 1M | Uncompressed | 130.2 | 124.6 |
| 10M | Compressed, about 300 bytes | 1,055 | 785.3 |
| 1M | Compressed, about 2.8 KB | 608.7 | 606.7 |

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
| Machine | Apple silicon Mac, macOS |
| Storage | 8 GB RAM disk. No result comes from an SSD |
| RocksDB | 11.8.1, through the `rocksdb` crate 0.25.0 |
| File cache | Bypassed on both engines (direct I/O; `F_NOCACHE` on macOS) |
| Log | Not synced on each write, on both engines |
| Runs | 3 or 5 pairs per test, as the tables show |

**Both engines** use 4 KiB blocks, 64 MiB memtables, 64 MiB tables, a 256 MiB first level and a level multiplier of 10. Every store is fully compacted before the tests. Each test starts with an untimed warm-up. A test that writes starts from a fresh copy of the store.

**Cache.** Both engines have the same cache capacity. In the uncompressed tests with 10M keys, half of the 80 MiB is for blocks and half for single entries (Gluon's entry cache, RocksDB's row cache). In all other tests it is all block cache. With compression, Gluon's cache holds compressed values and RocksDB's holds uncompressed blocks.

**RocksDB** runs without statistics, and with its default readahead and perf level. It uses `HyperClockCache`, a Bloom filter with 10 bits per key and up to 6 background jobs. Its other options are in [`rocksdb_engine.rs`](crates/gluon-bench/src/rocksdb_engine.rs).

**Gluon, uncompressed.** These tests use another table layout than the default. These are the `gluon-bench` flags:

```text
--codec none --value-layout runs --inline-value-max 512 --lean-pages off
--key-page-share 100 --l0-stop-trigger 12
```

With 10M keys, Gluon also ran with `--memory-budget 350099632` (about 334 MiB) and `--entry-cache-share 50`. The default budget is 256 MiB. Gluon was not tested with its default layout on uncompressed values.

**Gluon, compressed.** All options keep their defaults, except the cache size and the memory budget. `gluon-bench` raises the budget to fit the larger caches: to 341,960,908 bytes for 80 MiB and 526,510,284 bytes for 256 MiB.

**Other programs.** The Mac's own background programs kept running. In 12 of the uncompressed runs, they and the RAM disk used more than two cores.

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

"Zipfian" means a few keys get most of the requests (exponent 0.99). "Single" is one thread running the whole mix. "N readers" is N threads sharing the reads. The writes of the mix are left out unless a writer is listed, so YCSB E with N readers is scans only.

## Range deletes

1M keys, 100-byte values, no compression, a 64 MiB block cache on both engines (RocksDB's `LRUCache` here). Times are in nanoseconds per operation, so **lower is better**. They are the mean of two runs per engine, taken alternately in one session, with 200,000 gets per reader. This was an earlier session than the one behind the tables above, with an earlier build of Gluon. RocksDB collected no statistics, and its compaction readahead was off.

| Operation | Readers, or range deletes in memory | Gluon, ns | RocksDB, ns | Speedup |
|---|---|---:|---:|---:|
| Get, key under a range delete | 1 reader | 31.2 | 175.6 | 5.63 |
| Get, key under a range delete | 4 readers | 34.3 | 314.8 | 9.18 |
| Get, key under a range delete | 8 readers | 48.7 | 606.4 | 12.45 |
| Get, missing key | 1 reader | 69.4 | 164.8 | 2.37 |
| Get, missing key | 4 readers | 74.4 | 199.7 | 2.68 |
| Get, missing key | 8 readers | 92.2 | 460.9 | 5.00 |
| Get, live key, 2,000 range deletes | 1 reader | 354.2 | 1,037.4 | 2.93 |
| Get, live key, 2,000 range deletes | 4 readers | 379.9 | 1,148.2 | 3.02 |
| Get, live key, 2,000 range deletes | 8 readers | 602.1 | 1,645.9 | 2.73 |
| Get, live key, no range delete | 1 reader | 282.1 | 761.8 | 2.70 |
| Get, live key, no range delete | 4 readers | 311.2 | 818.9 | 2.63 |
| Get, live key, no range delete | 8 readers | 508.5 | 1,147.8 | 2.26 |
| Write a range delete | 0 live | 2,404 | 2,648 | 1.10 |
| Write a range delete | 100 live | 2,322 | 2,571 | 1.11 |
| Write a range delete | 1,000 live | 2,576 | 2,635 | 1.02 |
| Write a range delete | 4,000 live | 2,477 | 2,678 | 1.08 |
| Write a put of the same size | 0 live | 1,841 | 1,910 | 1.04 |
| Write a put of the same size | 100 live | 1,841 | 1,990 | 1.08 |
| Write a put of the same size | 1,000 live | 1,826 | 2,024 | 1.11 |
| Write a put of the same size | 4,000 live | 1,779 | 1,944 | 1.09 |

- **Key under a range delete:** gets of 4,096 keys covered by one range delete that has not been compacted yet.
- **Missing key:** gets of 4,096 keys that do not exist, with no range delete in the store.
- **Live key:** gets of 4,096 cached keys. The 2,000 range deletes cover other keys; half are in memory and half in one table. They add 72, 69 and 94 ns per get to Gluon at 1, 4 and 8 readers, and 276, 329 and 498 ns to RocksDB.
- **Writes:** each write is its own batch, on a store that starts empty and has a 256 MiB memtable. Each range delete covers a new range that holds no keys. Most of the time goes to writing the log on both engines, so the results are close.

Gluon's `get` copies the value into a new `Vec`. The RocksDB test uses `get_pinned`, which avoids that copy.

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

**One difference remains.** `gluon-bench` always turns on RocksDB's statistics, and has no option to turn them off. The published results come from a modified copy without them. In three tests that ran both ways, statistics changed RocksDB's throughput by about 3% or less.

For the other uncompressed results:

- **Workloads:** `readrandom`, `readmissing`, and `ycsb-a` to `ycsb-f`. Add `--dist uniform` for `readrandom` and `readmissing`.
- **Threads:** leave out `--readers` for the "single" rows. Use `--readers 4 --writers 1` for the row with a writer.
- **Writes change the store.** Start each run of a workload that writes from a fresh copy of the loaded directory.
- **1M keys:** load with `--keys 1000000`. Use `--block-cache 8M` for both engines, or `256M` for the test with the large cache. Leave out `--memory-budget`, `--entry-cache-share` and `--rocks-row-cache`.
- **Operations at 10M keys:** 600,000, but 300,000 for YCSB E and 4,000,000 for missing keys.
- **Operations at 1M keys:** 600,000, but 450,000 for YCSB E, 300,000 for YCSB A and 2,400,000 with the 256 MiB cache.

`gluon-bench help` lists every option, and `scripts/profile` records a CPU profile of a run.

**Compressed values.** These results cannot be reproduced from this repository alone. The modified `gluon-bench` also read its values from JSON files, which are not published, and had options for RocksDB's compression and subcompactions. The one here generates random values and builds RocksDB without LZ4 and ZSTD.

**Range deletes.** This runs Gluon's side. The RocksDB side used a separate program that is not in this repository.

```sh
export GLUON_BENCH_DIR=/path/to/bench
GLUON_RDEL_BENCH_CELLS=load \
  cargo test -p gluon-storage --release --test rdel_bench -- --ignored --nocapture
GLUON_RDEL_BENCH_CELLS=write,get_live0,get_live,get_dead \
  cargo test -p gluon-storage --release --test rdel_bench -- --ignored --nocapture
```
