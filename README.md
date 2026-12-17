# Gluon

A SIMD-first key-value storage engine in Rust. The storage engine (`crates/gluon-storage`) is the foundation; a networked, distributed key-value store will be built on top of it later.

- `docs/research/`: research notes that feed the design
- `docs/design/`: design documents

## Performance vs RocksDB

Gluon is faster than RocksDB 11.8.1 in every head-to-head cell recorded below except one tie: 10M YCSB C at 8 readers (-0.5%, inside the 2.7% pass spread). Slice 058's A/B later measured that cell at 656K against RocksDB's 628.3K. Several cells are device-bound or WAL-bound, so their ratios are thin; the notes say which.

**Setup and fairness**
- **Mac runs:** Apple M3 Pro, 36 GiB, macOS, an 8G RAM disk (1 GiB for the 1M runs). The machine was shared, with a 1-minute load average of about 2.4-4.3 across the runs.
- **Data:** 1M or 10M keys of 16 B key + 100 B value, seed 1, random order, loaded once per engine with `--settle compact`. No compression on either engine, 4 KiB blocks.
- **I/O:** direct I/O on both engines (`--uncached`: `F_NOCACHE` on macOS, `O_DIRECT` on Linux), readahead off. Per-process RSS is recorded.
- **Cache:** the same mechanism at equal capacity. RocksDB uses HyperClockCache. Gluon's page cache is the same size. At 1M the cache is 8 MiB (or 256 MiB where the cell says so), with the entry cache off. At 10M the total is 80 MiB: Gluon uses 40 MiB of page cache and 40 MiB of entry cache, and RocksDB uses 40 MiB of block cache and 40 MiB of row cache.
- **Cells:** readers 1, 4 and 8 for `readrandom`, YCSB C and YCSB E; single-threaded YCSB A, B, D, F, `readmissing`. 600K ops per cell (300K for YCSB E at 10M).
- **Method:** runs are interleaved per cell, and every timed run has a profiled run. The Mac tables run Gluon only and compare it with stored RocksDB runs (see the notes under each table); the carbon and range-delete tables ran both engines in the same session.
- **Ratio direction:** in the Mac tables `R/G` is RocksDB / Gluon throughput, so below 1.00 means Gluon is faster. The Linux table uses G/R, where above 1.00 means Gluon is faster. The range-delete table uses R/G on ns/op, so above 1 means Gluon is faster.

### 1M keys (Mac, RAM disk), K ops/s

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

### 10M keys (Mac, RAM disk), K ops/s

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

### amd64 Linux (1M, real SATA SSD)

ThinkPad X1 Carbon, i7-3667U (Ivy Bridge, 2 cores / 4 threads, SSE4.2, no AVX2), 7 GB RAM, Intel SATA SSD (ext4), Linux 7.0, `main` at `2bcb1ea`. Direct I/O (`O_DIRECT`) on both engines, RocksDB 11.8.1 with no compression. Gluon has an 8 MiB cache with a 50% entry-cache share (4 MiB), and RocksDB has a 4 MiB HyperClock block cache plus a 4 MiB row cache. Load average was 2-5.5 during the run. G/R is Gluon / RocksDB, above 1.00 means Gluon is faster.

| cell | Gluon ops/s | RocksDB ops/s | G/R | Gluon CPU µs/op | RocksDB CPU µs/op |
|---|---:|---:|---:|---:|---:|
| readrandom r1 | 6,737 | 5,856 | 1.15 | 37.4 | 58.1 |
| readrandom r4 | 15,947 | 13,446 | 1.19 | 34.5 | 56.4 |
| readrandom r8 | 32,214 | 24,623 | 1.31 | 28.2 | 46.4 |
| YCSB C r1 | 19,377 | 15,104 | 1.28 | 12.3 | 23.2 |
| YCSB C r4 | 52,854 | 38,639 | 1.37 | 12.3 | 22.1 |
| YCSB C r8 | 102,381 | 71,125 | 1.44 | 9.3 | 18.6 |

Reads per op are equal on `readrandom` (0.950 against 0.951). Gluon's lead comes from about 40-50% less CPU per op. CPU time includes kernel time. Source: `the design notes`.

### Range delete (Mac, RAM disk, 1M)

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

### Baselines

- 1M Mac: `the design notes` (RocksDB column: `h2h-2026-12-11b.md`)
- 10M Mac: `the design notes` (RocksDB column: `h2h-2026-12-14-10m.md`)
- Floor analysis: `the design notes`
- amd64 Linux: `the design notes`
- Range delete: `the design notes`
