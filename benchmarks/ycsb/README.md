# YCSB: Gluon and RocksDB

Runs the core workloads A to F of [YCSB](https://github.com/brianfrankcooper/YCSB) on Gluon and on RocksDB 11.8.1, with and without compression. Both engines do the same operations on the same rows.

## Run it

You need macOS or Linux, Rust 1.95, a C++20 compiler with libclang (Debian: `clang libclang-dev`; macOS: the Xcode command line tools), Python 3, 3 GB of free disk and 2 GB of free memory. The first build compiles RocksDB, which takes some minutes. The set with compression then took 5 minutes on an Apple M3 Pro with a RAM disk; slower disks take longer. Close other programs first.

```sh
cd benchmarks/ycsb
python3 run.py --dir data/check --check     # 8,000 rows, no times: compares every returned row
python3 run.py --dir data/1                 # the comparison: both sets, 500,000 rows, 5 rounds
python3 run.py --dir data/2 --set compressed --rows 1000000 --rounds 3
```

`--dir` is a new or empty folder on the disk to measure. The stores that the script makes in it are deleted at the end; `report.md` (the tables) and `raw.txt` (two lines for each run: the workload and round, then the values, also reads, processor time and p99) stay. On Linux, take a folder on a real disk, not on `tmpfs`.

## The tables

- A value is the median of the rounds, with the lowest and the highest round in brackets. After it: how many times better Gluon is.
- **win** or **LOSS**: the medians differ by more than 3%, and Gluon is better, or worse, in every round. Anything else is a **tie**.
- **Peak memory** is what the system charges to the process, with the merges that follow the run: the physical footprint on macOS, the peak resident set (`VmHWM`) on Linux. The Linux number also holds the program and the lists of operations, a few MB in both engines.
- **Size on disk** is that of all files, after the merges that follow the run.

## What a run does

Each run is a new process with 8 threads on a copy of the same loaded and fully merged store. The engines take turns, in a new order each time. Rounds have new lists of operations, drawn from fixed seeds. The clock runs for the timed operations only. No row may be missing, and after each run all rows of the store are checked.

As in YCSB: the shares of the operations; keys (`user` and the FNV hash of the row number); ten fields of 100 bytes in the format of YCSB's RocksDB binding; the scrambled Zipf (0.99) and latest distributions; scans of 1 to 100 rows; an update that reads the row, changes one field and writes the row; a log that is written but not synced.

Different from YCSB:

- The bytes of a field are 50 random bytes, twice, after the rule that RocksDB's `db_bench` uses for values that compress to half. YCSB's own bytes hardly compress.
- The engines are called directly, without Java. The operations are drawn before the run.
- A tenth as many operations run before the clock starts, and loading ends with a full merge. The time of loading is not in the tables.

The program is our own, written after the rules and formulas in the sources of YCSB and `db_bench` (both Apache 2.0).

## Settings

| | Gluon | RocksDB |
|---|---|---|
| Compression | its default | LZ4, or ZSTD level 1, on every level |
| Tables | default | 4 KiB blocks with a hash index, `block_restart_interval` 1, `separate_key_value_in_data_block`; with ZSTD also interpolation search in the index |
| Filter | 11 bits per key | 11 bits per key |
| Memtable, table, first level | 64, 64, 256 MiB | the same; `max_write_buffer_number` 3, `level_compaction_dynamic_level_bytes` false |
| Background threads | 4 | 4, and up to 4 for each merge; `parallel_threads` 4 for compression |
| Memory limit | `memory_budget` 6 GiB, which is not reached | none |
| Reserve file | none (`reserve_bytes` 0) | has none |
| Cache | none | none |
| Table files | direct I/O; on Linux direct reads, and writes through the system's cache, which is emptied after each sync | direct I/O |

In the set without compression, both have it off and nothing else changes. Everything not listed is the default, so RocksDB has no compression dictionaries.

RocksDB's table form is the fastest that we found for reads of single rows, in tests with other rows. It was not tuned for the scans of E. RocksDB is called through a thin C layer, once for each operation and each row of a scan. Gluon is compiled together with the program, with link-time optimisation. The effect of both was not measured.

A Gluon store with default options also keeps a reserve file of 256 MiB. The size on disk is without it.

On a Mac with Apple silicon, both are compiled for the M1, elsewhere for the processor of your machine (`.cargo/config.toml`).
