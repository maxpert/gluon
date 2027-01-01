# Benchmarks

Gluon against RocksDB 11.8.1, measured on 2026-12-31 on one Apple M3 Pro (12 cores, 36 GiB of memory) with the data on a RAM disk. **Results on an SSD, and on other hardware, will differ.** **Bold** marks a result where RocksDB was better.

- [YCSB](#ycsb): the standard workloads, which you can repeat
- [Where RocksDB is better](#where-rocksdb-is-better)
- [Limits of this comparison](#limits-of-this-comparison)

## YCSB

The core workloads A to F of [YCSB](https://github.com/brianfrankcooper/YCSB): 500,000 rows of 1.1 KB, 8 threads, no cache in either engine, direct I/O for tables, log written but not synced. The numbers are medians of 5 rounds, with Gluon at commit `f523d333`.

RocksDB used each codec on every level, ZSTD at level 1. LZ4 with ZSTD only in the last level, a common setup, was not measured. Gluon's default can use compression dictionaries. RocksDB ran without them, which is its default. In an earlier run with dictionaries of up to 64 KiB, its stores were 1% (LZ4) and 3% (ZSTD) smaller, and no workload was more than 1% faster.

[`benchmarks/ycsb`](benchmarks/ycsb/README.md) has the program, the other settings and what differs from the official YCSB. The numbers were measured with an earlier version of this program, with the same engine settings.

**With compression:**

| | Operations per second: Gluon | LZ4 | ZSTD | Peak memory, MB: Gluon | LZ4 | ZSTD |
|---|---:|---:|---:|---:|---:|---:|
| A: half reads, half updates | 287k | 262k | 200k | 114 | 116 (tie) | 162 |
| B: 95% reads, 5% updates | 336k | 316k | 305k | 74 | **51** | **53** |
| C: reads only | 232k | 218k | 214k | 10 | 10 (tie) | 11 |
| D: 95% reads, mostly of the newest rows, 5% inserts | 899k | 830k | 755k | 75 | **51** | **54** |
| E: 95% scans of 1 to 100 rows, 5% inserts | 59.5k | 52.7k | 40.1k | 35 | **19** | **21** |
| F: half reads, half read-modify-writes | 224k | 209k | 182k | 113 | 113 (tie) | 157 |

C is slower than A because there is no cache: every read in C goes to a table file. In the other workloads, some rows are still in the memtable.

**Without compression:**

| | Operations per second: Gluon | RocksDB | Peak memory, MB: Gluon | RocksDB |
|---|---:|---:|---:|---:|
| A | 286k | 255k | 105 | 123 |
| B | 335k | 305k | 66 | **52** |
| C | 232k | 213k | 13 | **10** |
| D | 883k | 804k | 66 | **52** |
| E | 44.9k | 42.3k | 26 | **19** |
| F | 222k | 203k | 104 | 119 |

**Size on disk** after loading and a full merge, for 581 MB of rows and keys. RocksDB's stores were also smaller after every workload.

| | Gluon | RocksDB, LZ4 | RocksDB, ZSTD | RocksDB, no compression |
|---|---:|---:|---:|---:|
| With compression | 347 MB | **327 MB** | **267 MB** | |
| Without compression | 688 MB | | | **596 MB** |

When other programs used more than 2 processor cores, a workload was run again with all engines. That added 33 runs to the 90 with compression, and 4 to the 60 without. Three of the 90 count although other programs were that busy.

To repeat it:

```sh
cd benchmarks/ycsb
python3 run.py --dir /path/to/empty/folder
```

For single workloads and other settings there is [`gluon-bench`](crates/gluon-bench/README.md).

## Where RocksDB is better

- **Size on disk,** with and without compression.
- **Bytes written** in A and F (log, flushes and merges). A: 474 MB with LZ4, 511 MB in Gluon (ZSTD wrote 642 MB). F: 310 MB with LZ4 and 297 MB with ZSTD, 342 MB in Gluon. Without compression: 618 against 714 MB in A, 369 against 444 MB in F.
- **Peak memory** in B, D and E, and without compression also in C.
- **The slowest 1%** (p99) of updates in A: 130 µs with LZ4 against 156 µs, and 137 against 162 µs without compression. Of read-modify-writes in F: 150 µs with LZ4 against 160 µs.

Older tests, with JSON rows and a program that is not public, showed more:

- RocksDB wrote fewer bytes in every load.
- BlobDB (big values in separate files) merged 250,000 rows of mixed sizes on one thread in 0.431 s with LZ4, Gluon in 0.836 s. With 4 threads it used 118 MB for that, Gluon 179 MB.
- One big value from memory, on one thread and from one level, took 0.20 µs, in Gluon 0.26 µs.
- The keys alone of 1,000 rows of mixed sizes, from memory, on one thread and from several levels, took 115 µs with LZ4 and 92 µs with ZSTD, in Gluon 123 µs.

## Limits of this comparison

- A RAM disk has no seek or queue delays, so the results say little about slow or busy disks.
- The stores are small, and a run takes seconds.
- RocksDB cuts large merges into jobs and writes the first level once more. Gluon merges all levels in one step.
- Gluon syncs files with `F_FULLFSYNC`, RocksDB with plain `fsync`, which asks for less.
- Other data, codecs and settings were not tested. Neither was the speed of the AVX2 and AVX-512 code.
