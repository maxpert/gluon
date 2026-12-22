# Benchmarks

Gluon compared with RocksDB 11.8.1 on point reads, scans, mixed workloads, range deletes and compressed data.

- [Summary](#summary)
- [How to read the results](#how-to-read-the-results)
- [Setup](#setup)
- [Workloads](#workloads)
- [Uncompressed, 1M keys](#uncompressed-1m-keys)
- [Uncompressed, 10M keys](#uncompressed-10m-keys)
- [Compressed JSON, 1M records](#compressed-json-1m-records)
- [Range deletes](#range-deletes)
- [Reproducing the results](#reproducing-the-results)

## Summary

- **Scans:** Gluon is 1.9 to 2.4 times as fast on short scans of uncompressed data, and 4.0 to 6.3 times on compressed JSON.
- **Point reads:** Gluon is 1.1 to 1.5 times as fast with one reader and an 8 MiB or 80 MiB cache on uncompressed data. With 4 and 8 readers on 10M keys the engines are within about 4% of each other, and RocksDB is 0.5% ahead on YCSB C with 8 readers.
- **Compressed data:** Gluon is faster in all 24 read tests. Its tables are 3.7% larger, and its load takes 8% longer.

## How to read the results

These figures are indicative. Keep the following in mind:

- **RAM disk.** Every run used a RAM disk, so device latency is far lower than on an SSD, and results on your hardware will differ.
- **Shared machine.** The laptop was in use for other work during the runs. In the 10M-key tests, Gluon's three runs of the same workload differed by 1.6% to 17.5%. Treat differences of a few percent as ties.
- **Few repetitions, separate sessions.** Each section says how many runs its figures come from. For the uncompressed 1M and 10M tables, RocksDB was measured in separate, earlier sessions.
- **Unpublished raw data.** The logs behind these tables are not published.
- **Development builds.** The figures come from several builds of Gluon before its first release. The uncompressed tables use the `Runs` table layout, which is not the default.

**Speedup** is always Gluon's advantage: above 1 means Gluon is faster, below 1 means RocksDB is faster.

## Setup

| | |
|---|---|
| Machine | Apple M3 Pro (12 cores), 36 GiB of memory, macOS |
| Storage | RAM disk |
| RocksDB | 11.8.1, through the `rocksdb` crate 0.25.0 |
| File cache | Bypassed on both engines (direct I/O; `F_NOCACHE` on macOS) |
| Log | Not synced on each write, on both engines |

Both engines use 4 KiB blocks, 64 MiB memtables, 64 MiB tables, a 256 MiB first level and a level multiplier of 10. RocksDB uses a Bloom filter with 10 bits per key, `HyperClockCache` as its block cache unless stated otherwise, and has readahead turned off. The full list of RocksDB options is in [`rocksdb_engine.rs`](crates/gluon-bench/src/rocksdb_engine.rs).

Except in the range-delete tests, every store is loaded in random key order and fully compacted before the measurements, and each run starts with one untimed scan of the whole store to warm the cache.

## Workloads

| Name | Operations | Key choice |
|---|---|---|
| Random reads | Gets of existing keys | Uniform |
| Reads of missing keys | Gets of keys that do not exist | Uniform |
| Full scans | Scans of the whole store | |
| YCSB A | 50% gets, 50% updates | Zipfian |
| YCSB B | 95% gets, 5% updates | Zipfian |
| YCSB C | Gets only | Zipfian |
| YCSB D | 95% gets of recent keys, 5% inserts | Latest |
| YCSB E | 95% scans of up to 100 entries, 5% inserts | Zipfian |
| YCSB F | 50% gets, 50% read-modify-writes | Zipfian |

"Zipfian" means a few keys get most of the requests (exponent 0.99). "Single" is one thread running the whole mix. "N readers" is N threads sharing the reads. The writes of the mix are left out unless a writer is listed, so YCSB E with N readers is scans only.

## Uncompressed, 1M keys

16-byte keys, 100-byte values, no compression. The cache is 8 MiB unless stated otherwise. Gluon's figures are from one run each. RocksDB's are the median of three. Throughput is in thousands of operations per second.

| Workload | Threads | Gluon | RocksDB | Speedup |
|---|---|---:|---:|---:|
| Random reads | 1 reader | 105.5 | 86.6 | 1.22 |
| Random reads | 4 readers | 259.9 | 239.9 | 1.08 |
| Random reads | 8 readers | 258.2 | 247.5 | 1.04 |
| YCSB C | 1 reader | 213.4 | 145.9 | 1.46 |
| YCSB C | 4 readers | 540.2 | 433.5 | 1.25 |
| YCSB C | 8 readers | 541.2 | 448.1 | 1.21 |
| YCSB E, scans only | 1 reader | 85.0 | 41.0 | 2.07 |
| YCSB E, scans only | 4 readers | 292.6 | 137.6 | 2.13 |
| YCSB E, scans only | 8 readers | 359.2 | 152.3 | 2.36 |
| YCSB E | single | 83.3 | 40.9 | 2.04 |
| YCSB A | single | 343.4 | 258.8 | 1.33 |
| YCSB B | single | 230.0 | 166.4 | 1.38 |
| YCSB D | single | 415.0 | 268.7 | 1.54 |
| YCSB F | single | 209.0 | 157.5 | 1.33 |
| Reads of missing keys | single | 6,070.7 | 2,571.6 | 2.36 |
| Random reads, 256 MiB cache | single | 2,266.8 | 826.9 | 2.74 |
| YCSB A, 256 MiB cache | single | 764.1 | 505.9 | 1.51 |

With 4 and 8 readers, Gluon's threads spend nearly all their time reading from the device on random reads and YCSB C, so the engine itself makes less difference there.

## Uncompressed, 10M keys

16-byte keys, 100-byte values, no compression. Each engine has 80 MiB of cache, half for blocks and half for single entries (Gluon's entry cache, RocksDB's row cache). Gluon's figures are the median of three runs. RocksDB's are from one run. Throughput is in thousands of operations per second.

| Workload | Threads | Gluon | RocksDB | Speedup |
|---|---|---:|---:|---:|
| Random reads | 1 reader | 87.3 | 78.6 | 1.11 |
| Random reads | 4 readers | 240.6 | 231.2 | 1.04 |
| Random reads | 8 readers | 240.1 | 237.0 | 1.01 |
| YCSB C | 1 reader | 229.9 | 192.8 | 1.19 |
| YCSB C | 4 readers | 624.3 | 605.5 | 1.03 |
| YCSB C | 8 readers | 625.3 | 628.3 | 0.995 |
| YCSB E, scans only | 1 reader | 77.2 | 40.5 | 1.91 |
| YCSB E, scans only | 4 readers | 275.2 | 138.6 | 1.99 |
| YCSB E, scans only | 8 readers | 350.2 | 153.0 | 2.29 |
| YCSB A | 4 readers, 1 writer | 844.8 | 786.5 | 1.07 |
| YCSB A | single | 261.9 | 223.9 | 1.17 |
| YCSB B | single | 235.8 | 181.8 | 1.30 |
| YCSB D | single | 342.8 | 236.5 | 1.45 |
| YCSB F | single | 164.6 | 135.1 | 1.22 |
| Reads of missing keys | single | 2,797.9 | 1,486.0 | 1.88 |

YCSB C with 8 readers is a tie: Gluon is 0.5% slower, and its own runs differ by 2.7%. With 4 and 8 readers, random reads and YCSB C are limited by the device on both engines. Both do about the same number of device reads per operation (0.360 for Gluon and 0.361 for RocksDB on YCSB C).

## Compressed JSON, 1M records

1M GitHub event records from [GH Archive](https://www.gharchive.org/), about 2.8 KB each, with 16-byte keys. Gluon uses its default layout and codec. RocksDB uses LZ4 on the upper levels and ZSTD on the last one. Both engines ran in the same session, three times each.

Throughput is the median, in operations per second. The speedup is the median of the three paired ratios, so it can differ slightly from the ratio of the medians. For full scans, the unit is scans of the whole store per second.

| Workload | Readers | Gluon, 8 MiB cache | RocksDB, 8 MiB cache | Speedup | Gluon, 256 MiB cache | RocksDB, 256 MiB cache | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random reads | 1 | 80,120 | 45,077 | 1.78 | 141,975 | 50,286 | 3.03 |
| Random reads | 4 | 222,941 | 168,556 | 1.33 | 512,856 | 173,606 | 3.08 |
| Random reads | 8 | 221,455 | 186,319 | 1.18 | 555,339 | 203,592 | 2.73 |
| YCSB C | 1 | 145,280 | 70,473 | 2.06 | 392,241 | 114,302 | 3.42 |
| YCSB C | 4 | 463,654 | 251,604 | 1.84 | 1,246,981 | 456,554 | 2.78 |
| YCSB C | 8 | 453,334 | 286,250 | 1.60 | 1,069,484 | 495,602 | 2.91 |
| YCSB E, scans only | 1 | 19,000 | 3,358 | 5.68 | 19,777 | 4,965 | 3.96 |
| YCSB E, scans only | 4 | 65,429 | 12,040 | 5.78 | 71,180 | 17,376 | 3.99 |
| YCSB E, scans only | 8 | 82,994 | 12,274 | 6.31 | 88,078 | 20,677 | 4.26 |
| Full scans | 1 | 1.3 | 0.2 | 8.51 | 1.3 | 0.2 | 8.32 |
| Full scans | 4 | 4.2 | 0.6 | 7.06 | 3.7 | 0.5 | 6.90 |
| Full scans | 8 | 5.7 | 0.8 | 7.62 | 5.4 | 0.7 | 7.91 |

The smallest advantage in any single pair of runs was 1.06, for random reads with 4 readers and an 8 MiB cache.

**Size.** Gluon's tables take 628,867,072 bytes and RocksDB's 606,688,858, so Gluon's are 1.037 times as large.

**Load.** "Settle" is the time to finish all compactions after the load. These are medians of four paired loads with an 8 MiB cache:

| | Gluon | RocksDB |
|---|---:|---:|
| Load, s | 3.78 | 3.51 |
| Settle, s | 4.50 | 18.23 |
| Load plus settle, s | 8.28 | 21.74 |

Gluon takes 1.08 times as long to load, and 0.38 times as long to load and settle.

The read results above come from stores loaded with fewer compression threads (2, where the default is 4) and a lower `l0_stop_trigger` (12, where the default is 20). With those settings, a single load took Gluon 6.0 s and RocksDB 4.0 s, and load plus settle 10.7 s and 24.1 s. The table size is the same either way.

## Range deletes

1M keys, 100-byte values, no compression, a 64 MiB block cache on both engines (RocksDB's `LRUCache` here). Times are in nanoseconds per operation, so **lower is better**. They are the mean of two runs per engine, taken alternately in one session, with 200,000 gets per reader.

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

Use a directory on the storage you want to test. These commands (for `bash`) load both engines and run YCSB C with 8 readers, as in the 1M-key table:

```bash
dir=/path/to/bench
bench=target/release/gluon-bench
gluon="--uncached --block-cache 8M --codec none --value-layout runs --inline-value-max 512
  --lean-pages off --key-page-share 100 --l0-stop-trigger 12"
rocks="--engine rocksdb --uncached --block-cache 8M"

$bench load --dir $dir/gluon --keys 1000000 --order random --settle compact $gluon
$bench load --dir $dir/rocks --keys 1000000 --order random --settle compact $rocks

$bench run ycsb-c --dir $dir/gluon --ops 600000 --readers 8 --warmup-scan $gluon
$bench run ycsb-c --dir $dir/rocks --ops 600000 --readers 8 --warmup-scan $rocks
```

To run Gluon with its default layout, drop everything after `--codec none`. For the other results:

- **Workloads:** `readrandom`, `readmissing`, `scanall`, and `ycsb-a` to `ycsb-f`. Add `--dist uniform` for `readrandom` and `readmissing`.
- **Threads:** leave out `--readers` for the "single" rows. Use `--readers 4 --writers 1` for the row with a writer.
- **Writes change the store.** Start each run of a workload that writes from a fresh copy of the loaded directory.
- **Operations at 1M keys:** 600,000 with readers (150,000 for YCSB E). For the single rows: 300,000, but 30,000 for YCSB E, 2,000,000 for missing keys and 2,400,000 with the 256 MiB cache.
- **Operations at 10M keys:** 600,000, but 300,000 for YCSB E and 4,000,000 for missing keys.
- **Cache at 10M keys:** load both with `--block-cache 80M`. Then run Gluon with `--block-cache 80M --entry-cache-share 50`, and RocksDB with `--block-cache 40M --rocks-row-cache 40M`.

`gluon-bench help` lists every option, and `scripts/profile` records a CPU profile of a run.

**Range deletes.** This runs Gluon's side. The RocksDB side used a separate program that is not in this repository.

```sh
export GLUON_BENCH_DIR=/path/to/bench
GLUON_RDEL_BENCH_CELLS=load \
  cargo test -p gluon-storage --release --test rdel_bench -- --ignored --nocapture
GLUON_RDEL_BENCH_CELLS=write,get_live0,get_live,get_dead \
  cargo test -p gluon-storage --release --test rdel_bench -- --ignored --nocapture
```

**Compressed JSON.** These results cannot be reproduced from this repository alone. `gluon-bench` generates its own values and builds RocksDB without compression libraries.
