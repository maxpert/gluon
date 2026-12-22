# Value compression in Gluon

Gluon compresses values with `simdlz`, its LZ4-class block codec. It is on by default. This guide says what is compressed, what each setting changes, what it costs, and how to turn it off.

The defaults were chosen on real-world JSON values (GH Archive, the `gh-all` corpus) at 1M keys on one Apple M3 Pro with NEON and a RAM disk [i15]. Treat them as a starting point for other data and other devices.

Numbers carry a source tag:

| Tag | What it is |
|---|---|
| `[CE]`, `[OPT1]` | Measured on the engine |
| `[i13]` to `[i17]`, `[I6d]` | Measured on a prototype of the layout, not on the engine |
| `[H1]` | Measured on the engine in the compressed head-to-head against RocksDB |
| `[DEF1]` | Measured on the engine in the load comparison behind today's write defaults |
| `[slice 060]`, `[slice 061]` | Measured when that engine change landed |
| `[model]` | Calculated, not measured |
| `[not measured]` | No measurement exists |

## What is compressed

- **Values only.** Keys, indexes and filters are stored as they are, and so are the WAL and the memtable.
- **One value at a time.** A value is a candidate when it is longer than `compression.min_value_bytes` and at most `65_536` bytes. It is stored compressed only if that saves at least one eighth of its length. Otherwise it is stored raw. So small values are never compressed, and data that does not compress is not expanded.
- **Flushes and compactions.** Both write compressed tables. A compaction decompresses the values it rewrites and compresses them again for the output table.
- **One dictionary per table.** The writer trains a dictionary from the first part of each table's data. A table is written without one when its keys and values total less than about `4 MiB`, when that first part holds under `256 KiB` of candidate values, or when the dictionary would not save enough to pay for itself.
- **The block cache holds pages as they are on disk.** A compressed value stays compressed in the block cache and is decompressed each time it is read. The cache therefore holds more keys per byte, and every cache hit on a compressed value pays one decode. The optional entry cache (`entry_cache_share`, off by default) holds values after decompression.

A read needs no compression setting. Each table records what a reader needs, so you can change any setting between opens, and one store can hold tables written under different settings.

## The layout in one picture

With `value_layout` set to `Interleaved`, a table is one sequence of `4 KiB` pages [i15]. Key pages hold keys and short values. Longer values are packed back to back, across page boundaries, into value pages that sit next to the key page that owns them.

```text
key page K0 | value page | value page | key page K1 | value page | key page K2 | ...
            \______ values of K0 _____/            \ values of K1,
              the last page may also                 may start in the
              hold the start of K1's                 page before K1
```

Where a value goes depends on its **stored** length, which is the compressed length when it was compressed:

- at most `inline_value_max` bytes: in the key page, so one page read returns it;
- longer, up to `65_536` bytes raw: in the value pages;
- above `65_536` bytes raw: in separate large-value pages, not compressed.

A value page that several key pages share is written once. `max_back` bounds how far before its key page a value may start.

A small map in each table says which pages a cold get needs, so that it can read the key page and the value in one read.

The `Runs` layout is the alternative: longer values are grouped in separate runs of pages after their key page.

## The cost of a read, and why the defaults follow it

On the test machine's RAM disk one device read cost about 4.04 µs plus 0.060 µs for each KiB moved [i15]. From those two constants, one extra read costs as much as moving about 17 extra pages [model]. So the defaults prefer one longer read over two short ones, and keep short values in the key page.

These constants belong to one machine. On another device the break-even moves, and `interleave_get_pages` is the setting that follows it.

## Settings

All settings are fields of `Options` (the `compression.` ones are fields of `Options::compression`). They are checked at open: a value out of range is an `InvalidArgument` error that names the field, and nothing is clamped. They are fixed while a store is open.

"Changes bytes" means the setting changes what is written to disk. It applies to tables written from then on.

| Option | Default | Range | Changes bytes | Evidence for the default |
|---|---|---|---|---|
| `value_layout` | `Interleaved { max_back: 4 }` | `Runs`, or `Interleaved` with `max_back` `1..=16` | Yes | `max_back` 4 is the only value run at 1M keys [i15] |
| `interleave_get_pages` | 8 | `1..=64` | No | 8 chosen on a 20k-key store [i13] |
| `inline_value_max` | 1,024 | `0..=2,048` | Yes | 1,024 in every interleaved run at 1M keys [i15, i16, i17] |
| `old_version_inline_max` | 0 | `0..=inline_value_max` | Yes | No run had old versions [not measured] |
| `lean_pages` | true | `bool` | Yes | About 9% more entries per page without the empty value column, on the runs layout [slice 060]; not measured on the interleaved layout |
| `key_page_share` | 50 | `0..=100` | No | At 100, key pages can starve other pages in a small cache [slice 061] |
| `compression.codec` | `Simdlz` | `None`, `Simdlz` | Yes | Size and speed below [CE] |
| `compression.bottommost_codec` | `None` | `None`, `Some(codec)` | Yes | Only the same codec at every level was run [not measured] |
| `compression.min_value_bytes` | 512 | `64..=65_536` | Yes | 512 is the only value run [CE] |
| `compression.threads` | 4 | `1..=16` | No | With `l0_stop_trigger` at `20`, 4 threads loaded in 3.78 s and 2 in 4.77 s [DEF1] |
| `compression.decoder_contexts` | 8 | `1..=64` | No | One context per reader in the 8-reader test [OPT1] |

### `value_layout` and `max_back`

`Interleaved` packs longer values into value pages with no gap between key pages' values. `Runs` starts each group's values on a fresh page, which leaves unused space at the end of each run. On the compressed runs prototype, page-end slack was 115.7 bytes per key, of which 82.0 was at the ends of runs [I6d]. The interleaved prototype was also ahead of the runs prototype, by 1.014 to 1.187 times in the median, on point reads, short scans and full scans [i16, i17]. On the engine with compression on, interleaved was ahead of runs (with `lean_pages` off and `inline_value_max` at `2,048`) in 19 of 24 cells, with a geometric mean of 1.042 and 15% smaller tables [H1].

`max_back` is how many pages before its key page a value may start, `1..=16`. A larger value leaves less unused space and lets more key pages share a value page, so one damaged page can lose more values. The effect of values other than 4 on size and speed is [not measured].

Use `Runs` if you need tables in the older layout. Changing the layout needs no migration.

### `interleave_get_pages`

The most pages a cold point get reads in its one read. A longer range is read as the key page first and then the value's pages. `1` always reads the key page first. On the prototype store with 20k keys, device reads per get were 1.122 with no combined read, 1.009 at 5, 0.976 at 8 and 0.975 at 16 [i13].

Raise it if your device charges much more for a read than for the bytes in it. Lower it if bandwidth is the limit. At 1M keys only 8 has been run [not measured].

### `inline_value_max`

Values whose stored length is at most this stay in the key page. Raise it, up to `2,048`, to serve more point gets with one page. Lower it if you mostly scan keys without reading values, since a key-only scan still reads inline values. The effect of other limits on the engine is [not measured].

### `old_version_inline_max`

The same limit for versions of a key older than its newest. It only matters when snapshots keep old versions. At `0`, old versions go to the value pages and do not take room in key pages. Its effect is [not measured].

### `lean_pages`

Drops bytes that carry no information: sequence numbers no reader can tell apart at the bottom level, and an empty value column. Turn it off only if you need the previous page format. Readers handle both.

### `key_page_share`

The most of the block cache, in percent, that key pages may hold protected from eviction. It applies to tables in the `Runs` layout. Interleaved tables protect no key page, so on a store that holds only those it has no effect.

### `compression.codec` and `compression.bottommost_codec`

`codec` is used by flushes and by compactions that have data below their output. `bottommost_codec` is used by a compaction with nothing below its output, and `None` means the same as `codec`. So `bottommost_codec = Some(Codec::None)` compresses the upper levels only, and `codec = Codec::None` with `bottommost_codec = Some(Codec::Simdlz)` compresses only the bottom level. Neither split has been timed [not measured].

### `compression.min_value_bytes`

Only values longer than this are considered. Lower it if your values are shorter than the default and repetitive, so that a dictionary can help. Raise it to spend less write CPU and to skip the decode when reading short values. Values other than 512 are [not measured].

### `compression.threads`

Encode worker threads, shared by flushes and compactions. They exist only with `background: Background::Threads`, which is the default. With `Background::Inline` and `Manual`, encoding runs on the thread doing the flush or compaction. The thread count changes no byte on disk, unless it makes the store open without dictionaries (see Memory). More threads can load faster and use more memory (see below). At the default `memory_budget`, the default of `4` is the most that keeps dictionaries, so raise `memory_budget` before you raise it.

### `compression.decoder_contexts`

The number of decoders in the store's pool. A read of a compressed value borrows one for the length of one decode, and waits if none is free. A decoder that last served another table first copies that table's dictionary into itself, which costs about 1.0 to 1.3 µs [model]. Raise it if you have more concurrent readers than contexts, or reads spread over many tables. Lower it to save memory. `Db::decoder_pool_stats` counts rebinds and waits.

## Which settings for which workload

None of these has a benchmark for the workload named. They follow from what each setting does.

| Workload | What to consider |
|---|---|
| Point reads dominate | Keep the defaults. Set `compression.decoder_contexts` to at least the number of reader threads. If most reads hit the cache and decode time matters, compare with compression off |
| Scans dominate | Keep `Interleaved`. A scan decodes each value it returns, so compare with compression off if CPU is the limit |
| Small values | Values of at most `compression.min_value_bytes` are stored raw, so compression does nothing for them. Turning it off returns the encode memory |
| Large values | Above `inline_value_max` stored bytes, a cold get reads value pages as well as the key page. Above `65_536` bytes raw, values are not compressed |
| Memory-tight | Lower `compression.decoder_contexts` and `compression.threads`, or turn compression off |

## Measured size and speed

### Against RocksDB

Gluon was compared with RocksDB 11.8.1, with LZ4 on the upper levels and ZSTD on the bottom one, on `1M` records of `gh-all` [H1]. Gluon ran at its default value layout and codec, with the write defaults of the time: `l0_stop_trigger` `12` and `compression.threads` `2`.

- Gluon was faster in 24 of 24 cells, by 1.18 to 8.5 times in the median ratio of ops/s [H1].
- Its tables were 1.037 times the size of RocksDB's [H1].
- Its load was slower, 6.0 s against 4.0 s [H1].
- Load plus settle took 10.7 s for Gluon and 24.1 s for RocksDB [H1].

The load was then measured again with today's defaults, `l0_stop_trigger` `20` and `compression.threads` `4`, on the same data. These are medians of 4 paired loads [DEF1].

| | Gluon | RocksDB |
|---|---|---|
| Load, s [DEF1] | 3.78 | 3.51 |
| Settle, s [DEF1] | 4.50 | 18.23 |
| Load plus settle, s [DEF1] | 8.28 | 21.74 |

Gluon's load is still slower, by about 8% [DEF1]. The read cells were not run again with these defaults.

The conditions and every cell are in the [README](README.md#performance-vs-rocksdb), under the table marked "Compressed". Its other benchmark tables are for uncompressed stores.

### Size

The engine stored the `gh-all` corpus at 1M keys, with 16-byte keys, the default settings and after `compact_all`, in 628.87 bytes per key [CE]. Today's write defaults gave the same table bytes [DEF1]. That counts table files only, not the WAL, the manifest or the reserve file. The reference RocksDB store, with LZ4 on the upper levels and ZSTD on the bottom one, took 606.69 bytes per key [i15]. So Gluon's tables were 1.037 times its size [CE].

| Part of the table | Bytes per key |
|---|---|
| Key pages, with their inline values | 318.42 [CE] |
| Value pages | 306.38 [CE] |
| Get map | 0.39 [CE] |
| Dictionaries | 0.66 [CE] |
| Filter | 1.42 [CE] |
| Index | 1.56 [CE] |
| Footer | 0.04 [CE] |

The size of the same data on an uncompressed Gluon store is [not measured].

### Write speed

Test data: 20,000 keys with JSON-like values of 600 to 3,000 bytes, one in ten random, on an in-memory file system, runs layout [CE]. Throughput is in raw key and value bytes.

| Operation | Result |
|---|---|
| Flush, compression off | about 550 to 570 ns per value [CE] |
| Flush, `Simdlz`, four flushes | 280 MB/s, 6.5 µs per value [CE] |
| Flush, `Simdlz`, one flush of all the data | 469 MB/s [OPT1] |
| Compaction, `Simdlz`, raw inputs | 450 MB/s [CE] |
| Compaction, `Simdlz`, compressed inputs | 555 MB/s [CE] |
| Compaction on real files with 1, 2 and 4 encode threads | 439, 657 and 763 MB/s [CE] |

Training a dictionary took about 16.5 ms per table, so several flushes of a few MiB each, above the `4 MiB` a dictionary needs, are slower per byte than one large one [OPT1].

### Read speed

These are reads of compressed values from stores held whole in the cache, so they show CPU cost, not device cost [OPT1]. Values are decoded with a dictionary.

| Point get of a compressed value [OPT1] | 1 reader | 4 readers | 8 readers |
|---|---|---|---|
| Interleaved layout, ns per get [OPT1] | 681 | 859 | 1,162 |
| Runs layout, ns per get [OPT1] | 667 | 845 | 1,175 |
| The same entries stored raw, earlier run, ns per get [OPT1] | 325 | 545 | 1,000 |

A scan of compressed values cost 1.82 to 2.00 times as much per entry as the same scan of raw values [OPT1]. Cold reads from a device with compression on, against an uncompressed store, are [not measured].

## Memory

Everything below is charged against `Options::memory_budget`.

| What | How much |
|---|---|
| Decoder pool, charged at every open, also with compression off | `197_087` bytes per context, about 1.50 MiB at 8 contexts [model] |
| Background reserve, compression off, `Interleaved` | about 14.9 MiB [model] |
| Background reserve, compression on, `Interleaved`, 4 threads | about 37.1 MiB, for one flush and one compaction together [model] |
| Each open table that has a dictionary | at most `64 KiB`, once a compressed value in it has been read [model] |

The background reserve with compression on grows with `compression.threads`: each job holds an encoder per thread and one more, and a window of values queued for each thread [model].

**Watch the budget when you enlarge the block cache.** With every other option at its default, the default `memory_budget` of `256 MiB` has about 1.4 MiB to spare [model]. At that budget, changing one setting at a time, dictionaries need a block cache of at most `9_865_180` bytes (the default is `8_388_608`), at most `4` encode threads (the default) and at most `15` decoder contexts. The open fails above a `21_268_568` byte block cache or `8` encode threads; every accepted number of decoder contexts opens. If the shares no longer fit, the store first opens **without dictionaries**: it still compresses, value by value, but the ratio is worse by an amount that is [not measured]. If they do not fit even then, the open fails with an error that names the budget needed. So when you raise `block_cache_bytes`, `memtable_bytes`, `compression.threads` or `compression.decoder_contexts`, raise `memory_budget` too, and check `Db::compression_mode`: it returns `Dictionaries`, `NoDictionary` or `Off`. If you want a larger block cache and cannot raise the budget, lower `compression.threads`: each thread fewer frees about 2.5 MiB [model].

## Reading `Db::stats`

`Db::stats` reads nothing from disk. It reports what the tables loaded right now hold, and what reads have done since the open.

| Field | Meaning |
|---|---|
| `levels[n].ilv_tables`, `runs_tables` | Tables of each layout on the level |
| `levels[n].key_pages`, `value_pages`, `map_pages`, `map_bytes` | Pages by kind |
| `levels[n].packed_raw_bytes` | Raw length of all compressed values on the level |
| `levels[n].tables_not_loaded` | Tables left out of the counts above |
| `reads.cold_gets_map`, `cold_gets_key_page`, `cold_gets_fallback` | Cold gets on interleaved tables: one combined read, key page first, or no map |
| `reads.get_pages_read` | Pages those gets read |

For counts that need the data walked, run `Db::verify`. Its `table_reports` give, per table, `packed_values` (values stored compressed), `inline_values` and `out_of_line_values`. It reads the whole store.

## Changing settings on a store

Close the store and open it with the new options. Existing tables stay readable and keep their old form until a compaction rewrites them. New flushes and compactions use the new settings.

To convert the whole store now, call `compact_all`. It rewrites every table when one of them has another layout (`Runs` or `Interleaved`) or another codec than the options ask for, also on a store that is already compacted. It needs the time and disk space of a full compaction.

- **Tables that stay raw.** A table in which compression helped no value looks the same as one written with compression off. So with compression on, `compact_all` rewrites a store that holds such a table once more and moves it one level down. After that the store is one level deeper than its size needs, and later calls, also after a reopen, leave it alone. For the same reason, turning compression on does not convert raw tables in a store that is already deeper than its size needs: write a key first, as below.
- **Other settings.** On a store that is already compacted, `compact_all` alone does not notice a changed page setting such as `inline_value_max`. First write something, for example a delete of a key you never use, and then call `compact_all`. That new write is merged down through every level, which rewrites every table. Do the same to compress a store that is already deeper than its size needs, and for a store whose data is already in the deepest level, which `compact_all` cannot move down to convert.

## Turning compression off

Set `compression.codec` to `Codec::None` and leave `compression.bottommost_codec` as `None`. The store then writes raw values. The decoder pool stays, because older compressed tables still have to be read. To convert existing data, call `compact_all`, as in the section above.

The example below writes a compressed store, then turns compression off and converts it. The delete before the second `compact_all` is not needed for a change of codec. It runs on the in-memory `SimFs`.

```rust
// example: settings
use std::path::Path;
use std::sync::Arc;

use gluon_storage::compress::Codec;
use gluon_storage::db::ValueLayout;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Options};

let fs = Arc::new(SimFs::new());
let dir = Path::new("/db");

let mut options = Options::default();
options.value_layout = ValueLayout::Interleaved { max_back: 4 };
options.inline_value_max = 1024;
options.lean_pages = true;
options.compression.codec = Codec::Simdlz;
// No reserve file, since this store lives in memory.
options.reserve_bytes = Some(0);

// Values that are long enough to be candidates, and repetitive.
let key = |i: u32| format!("event{i:06}").into_bytes();
let value = |i: u32| format!("{{\"id\":{i},\"type\":\"PushEvent\"}}").repeat(30);
// How many values the store holds compressed.
let compressed = |db: &Db| -> u64 {
    let report = db.verify().unwrap();
    assert_eq!(report.problems_total, 0);
    report.table_reports.iter().map(|t| t.packed_values).sum()
};

let db = Db::open(fs.clone(), dir, options.clone()).unwrap();
for i in 0..1000 {
    db.put(&key(i), value(i).as_bytes()).unwrap();
}
db.compact_all().unwrap();
assert_eq!(compressed(&db), 1000);
assert!(db.stats().levels.iter().any(|l| l.packed_raw_bytes > 0));
db.close().unwrap();

// Turn compression off. The compressed tables stay readable.
options.compression.codec = Codec::None;
options.compression.bottommost_codec = None;
let db = Db::open(fs.clone(), dir, options).unwrap();
assert_eq!(db.get(&key(7)).unwrap(), Some(value(7).into_bytes()));

// Convert: one write, here a delete of an unused key, then compact_all.
db.delete(b"unused-key").unwrap();
db.compact_all().unwrap();
assert_eq!(compressed(&db), 0);
assert_eq!(db.get(&key(7)).unwrap(), Some(value(7).into_bytes()));
db.close().unwrap();
```

## Limits and known gaps

- A value can be at most `64 MiB`. Values above `65_536` bytes are not compressed.
- The on-disk format is frozen as described in [FORMAT.md](FORMAT.md), but no release has been made. Development builds from before the freeze may not read these tables.
- The only codec is `Simdlz`. There is no stronger codec for the bottom level.
- Only one corpus, `gh-all`, at 1M keys, on one machine with NEON, backs the size figure and the defaults [CE, i15]. Other corpora, 10M keys and x86 are [not measured]. The AVX2 code has run only under emulation, where its output matched the scalar code.
- Reverse scans, a full scan through one iterator and a mixed point-and-scan workload have not been timed on the layout [not measured].
- `old_version_inline_max` above `0`, `max_back` other than 4, and `interleave_get_pages` other than 8 at 1M keys are [not measured].
- How often decoders rebind with many tables, and the cost of the first read of a table's dictionary, are [not measured].
- `gluon-fsck --repair` writes tables with the default settings, so it compresses a store that was written with compression off. To get raw values back, open the repaired store with compression off and call `compact_all`. A program that calls `repair` itself chooses the settings with `RepairOptions::open`.
- A damaged value page loses every value that touches it, which can belong to several key pages. A damaged compressed value is reported as a `Corruption` error.
