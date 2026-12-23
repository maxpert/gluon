# Compression and table layout

Gluon compresses values with `simdlz`, a fast block codec in the same class as LZ4. Compression is on by default. This guide explains what is compressed, what each setting does, what it costs, and how to change settings on an existing store.

If you only want one answer: keep the defaults. Turn compression off if your values do not compress, or if read CPU matters more to you than disk space.

- [What is compressed](#what-is-compressed)
- [Table layout](#table-layout)
- [Settings](#settings)
- [Choosing settings](#choosing-settings)
- [Size and speed](#size-and-speed)
- [Memory](#memory)
- [Statistics](#statistics)
- [Changing settings on a store](#changing-settings-on-a-store)
- [Turning compression off](#turning-compression-off)
- [Limits](#limits)

## What is compressed

- **Values only.** Keys, indexes, filters, the write-ahead log and the in-memory tables are not compressed.
- **One value at a time.** A value is considered when it is longer than `compression.min_value_bytes` (128) and at most 65,536 bytes. It is stored compressed only if that saves at least one eighth of its length. Data that does not compress is stored as it is.
- **In flushes and compactions.** A compaction decompresses the values it rewrites and compresses them again.
- **With a dictionary per table.** The writer trains a dictionary on the first part of each table, which helps with values that resemble each other, such as JSON records. It skips the dictionary for tables with less than about 4 MiB of data or too few values long enough to compress, and when the dictionary would not pay for itself.

**Caching.** The block cache holds pages as they are on disk. Compressed values stay compressed there, so the cache holds more of them, but every read of one costs a decompression. The optional entry cache (`entry_cache_share`, off by default) holds decompressed values.

**Reading needs no settings.** Each table records what a reader needs. You can change settings between opens, and one store can hold tables written with different settings.

## Table layout

A table is a file of 4 KiB pages. **Key pages** hold keys and short values. **Value pages** hold longer values. In the default layout, `Interleaved`, values are packed back to back into value pages next to the key page they belong to:

```text
key page K0 | value page | value page | key page K1 | value page | key page K2 | ...
            \______ values of K0 _____/            \ values of K1,
              the last page may also                 may start in the
              hold the start of K1's                 page before K1
```

Where a value goes depends on its stored length, which is the compressed length if it was compressed:

| Value | Stored in |
|---|---|
| Up to `inline_value_max` bytes stored | The key page, so one page read returns it |
| Longer, up to 65,536 bytes uncompressed | Value pages |
| Above 65,536 bytes uncompressed | Separate pages for large values, never compressed |

A small map in each table tells a point read which pages it needs, so that it can fetch the key page and the value in one read.

The other layout, `Runs`, starts the values of each key page on a fresh page. That leaves more unused space.

[FORMAT.md](FORMAT.md) specifies both layouts byte by byte.

## Settings

All settings are fields of `Options`; those that start with `compression.` are fields of `Options::compression`. A value out of range makes the open fail with an `InvalidArgument` error that names the field. Settings cannot change while a store is open.

"Changes files" means that the setting changes what is written to disk, for tables written from then on.

| Option | Default | Range | Changes files |
|---|---|---|---|
| `value_layout` | `Interleaved { max_back: 4 }` | `Runs`, or `Interleaved` with `max_back` `1..=16` | Yes |
| `interleave_get_pages` | 8 | `1..=64` | No |
| `inline_value_max` | 1,024 | `0..=2,048` | Yes |
| `old_version_inline_max` | 0 | `0..=inline_value_max` | Yes |
| `lean_pages` | true | `bool` | Yes |
| `key_page_share` | 50 | `0..=100` | No |
| `compression.codec` | `Simdlz` | `None`, `Simdlz` | Yes |
| `compression.bottommost_codec` | `None` (same as `codec`) | `None`, `Some(codec)` | Yes |
| `compression.min_value_bytes` | 128 | `64..=65_536` | Yes |
| `compression.threads` | 4 | `1..=16` | No |
| `compression.decoder_contexts` | 8 | `1..=64` | No |

The defaults were chosen on JSON records on one Apple M3 Pro with a RAM disk. Measure on your own data and hardware before you change a layout setting.

### `compression.codec` and `compression.bottommost_codec`

`codec` is used for flushes and for compactions that have older data below their output. `bottommost_codec` is used when there is nothing below, and `None` means "the same as `codec`". For example, `bottommost_codec = Some(Codec::None)` compresses only the upper levels.

### `compression.min_value_bytes`

Only values longer than this are compressed. Lower it if your values are short and repetitive. Raise it to spend less CPU on writes, and on reads of short values.

### `compression.threads`

The number of threads that compress values, shared by flushes and compactions. They are used only with `Background::Threads`, the default. More threads load data faster and use more memory. At the default `memory_budget`, 4 is the most that leaves room for dictionaries, so raise the budget first.

### `compression.decoder_contexts`

The number of decoders in the store. A read borrows one for each compressed value, and waits if none is free. Set it to at least the number of threads that read at the same time. A decoder that last served another table must first copy in that table's dictionary, which takes an estimated 1.0 to 1.3 µs, so more contexts also help when reads are spread over many tables. `Db::decoder_pool_stats` counts the waits and the copies (`rebinds`).

### `value_layout` and `max_back`

`Interleaved` or `Runs`, as described in [Table layout](#table-layout). `max_back` is how many pages before its key page a value may start. A larger value leaves less unused space, but lets more key pages share a value page, so one damaged page can affect more values.

### `inline_value_max`

Values whose stored length is at most this are kept in the key page. Raise it to serve more point reads with one page. Lower it if you mostly scan keys without reading values, because such a scan still reads inline values.

### `old_version_inline_max`

The same limit for older versions of a key, which exist only while a snapshot needs them. At 0, old versions take no room in key pages.

### `interleave_get_pages`

The most pages that a point read fetches in its one combined read. If a value needs more, the key page is read first and the value after it. At 1, the key page is always read first. Raise it if your device charges much more for each read than for each byte. Lower it if bandwidth is the limit.

### `lean_pages`

Leaves out bytes that carry no information: sequence numbers that no reader can tell apart, and empty value columns. Readers handle both forms, so there is rarely a reason to turn it off.

### `key_page_share`

The most of the block cache, in percent, that key pages may hold protected from eviction. It applies only to tables in the `Runs` layout. At 100, key pages can crowd out all others in a small cache.

## Choosing settings

These suggestions follow from what each setting does. They are not benchmark results.

| Workload | Suggestion |
|---|---|
| Mostly point reads | Keep the defaults, with `compression.decoder_contexts` at least the number of reader threads. If most reads hit the cache, compare with compression off |
| Mostly scans | Keep `Interleaved`. A scan decompresses every value it returns, so compare with compression off if CPU is the limit |
| Small values | Values up to `compression.min_value_bytes` are never compressed. If all of yours are, turn compression off to free its memory |
| Large values | Values above 65,536 bytes are not compressed. Compress them yourself if that is worth it |
| Little memory | Lower `compression.decoder_contexts` and `compression.threads`, or turn compression off |

## Size and speed

These figures come from one Apple M3 Pro laptop (NEON). They show what compression costs, and will differ on other data and machines. They were measured with an earlier version of `simdlz` and with `compression.min_value_bytes` at 512. [BENCHMARKS.md](BENCHMARKS.md#compressed-json-1m-records) compares Gluon with RocksDB on compressed data.

### Size

1M GitHub event records (JSON) with 16-byte keys take 628.87 bytes per key after a full compaction with the default settings. RocksDB with LZ4 on the upper levels and ZSTD on the last one takes 606.69 bytes per key, so Gluon's tables are 1.037 times as large.

| Part of the table | Bytes per key |
|---|---:|
| Key pages, with their inline values | 318.42 |
| Value pages | 306.38 |
| Index | 1.56 |
| Filter | 1.42 |
| Dictionaries | 0.66 |
| Map for point reads | 0.39 |
| Footer | 0.04 |

This counts table files only, not the log, the manifest or the reserve file.

### Write speed

Measured on 20,000 JSON-like values of 600 to 3,000 bytes, one in ten of them random, with the `Runs` layout. Except in the last row, the store is in memory.

| Operation | Result |
|---|---|
| Flush without compression | 550 to 570 ns per value |
| Flush with compression, four small flushes | 6.5 µs per value (280 MB/s) |
| Flush with compression, one large flush | 469 MB/s |
| Compaction of uncompressed tables into compressed ones | 450 MB/s |
| Compaction of compressed tables | 555 MB/s |
| Compaction on real files with 1, 2 and 4 threads | 439, 657 and 763 MB/s |

Training a dictionary takes about 16.5 ms per table, which is why several small flushes are slower than one large one.

### Read speed

Point reads from a store that fits in the cache, so this is CPU cost only, in nanoseconds per read:

| Values | 1 reader | 4 readers | 8 readers |
|---|---:|---:|---:|
| Compressed, `Interleaved` layout | 681 | 859 | 1,162 |
| Compressed, `Runs` layout | 667 | 845 | 1,175 |
| Uncompressed (measured in a separate run) | 325 | 545 | 1,000 |

A cached scan costs 1.82 to 2.00 times as much per entry with compressed values as with uncompressed ones.

## Memory

Compression memory is part of `Options::memory_budget`:

| Use | Size |
|---|---|
| Decoders, also with compression off | 131,391 bytes each, about 1.00 MiB for 8 |
| Flushes and compactions, compression off | about 14.9 MiB |
| Flushes and compactions, compression on, 4 threads | about 38.1 MiB |
| Each open table with a dictionary | at most 64 KiB, once a compressed value in it has been read |

**Raise the budget when you raise a share of it.** At the defaults, the 256 MiB budget has only about 0.9 MiB to spare. When you raise `block_cache_bytes`, `memtable_bytes`, `compression.threads` or `compression.decoder_contexts`, raise `memory_budget` too. If the shares no longer fit:

1. The store opens **without dictionaries**. Values are still compressed, but less well.
2. If that does not fit either, the open fails with an error that names the budget needed.

These are the limits at the default budget when you change one setting and leave the others at their defaults:

| Setting | Default | Most that keeps dictionaries | Most that opens |
|---|---:|---:|---:|
| `block_cache_bytes` | 8,388,608 | 9,309,500 | 20,811,096 |
| `compression.threads` | 4 | 4 | 8 |
| `compression.decoder_contexts` | 8 | 15 | 64 |

`Db::compression_mode` tells you what you got: `Dictionaries`, `NoDictionary` or `Off`. If you need a larger block cache and cannot raise the budget, lower `compression.threads`. Each thread less frees about 2.7 MiB, down to 2 threads. With dictionaries, 1 thread reserves as much as 2, because training a dictionary needs that room.

## Statistics

`Db::stats` reads nothing from disk. These fields concern layout and compression:

| Field | Meaning |
|---|---|
| `levels[n].ilv_tables`, `runs_tables` | Tables in the `Interleaved` and `Runs` layouts |
| `levels[n].key_pages`, `value_pages`, `map_pages`, `map_bytes` | Pages by kind |
| `levels[n].packed_raw_bytes` | Uncompressed length of all compressed values |
| `levels[n].tables_not_loaded` | Tables that are left out of the counts above |
| `reads.cold_gets_map`, `cold_gets_key_page`, `cold_gets_fallback` | Uncached point reads that used one combined read, that read the key page first, and that had no map |
| `reads.get_pages_read` | Pages read by those point reads |

`Db::verify` reads the whole store and counts values per table in `table_reports`: `packed_values` (compressed), `inline_values` and `out_of_line_values`.

## Changing settings on a store

Close the store and open it with the new options. New flushes and compactions use them. Existing tables stay readable, and are converted when a compaction rewrites them.

To convert the whole store at once, write something and then call `compact_all`:

```text
db.delete(b"some-unused-key")?;
db.compact_all()?;
```

The write matters because `compact_all` may otherwise leave a fully compacted store as it is. On its own it notices a changed layout (`Runs` or `Interleaved`) or codec, but not a change to a setting such as `inline_value_max`. Even for a layout or codec change, it can skip a store whose data already sits in a deeper level than its size needs. A new write is merged down through every level, which rewrites every table.

A full compaction takes time, and needs enough free disk space for the new tables beside the old ones.

If compression is on and a table holds no value that compresses, `compact_all` cannot tell it from a table written with compression off. It then rewrites the store once more, one level deeper, and leaves it alone after that.

## Turning compression off

Set `compression.codec` to `Codec::None` and leave `compression.bottommost_codec` as `None`. New tables then hold uncompressed values. The decoders stay in memory, because older tables may still need them.

This example writes a compressed store, turns compression off and converts the store. It uses `SimFs`, an in-memory file system.

```rust
// example: settings
use std::path::Path;
use std::sync::Arc;

use gluon_storage::Codec;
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

## Limits

- `simdlz` is the only codec. There is no slower, stronger codec for the last level.
- Values above 65,536 bytes are not compressed. The largest value Gluon accepts is 64 MiB.
- A damaged value page affects every value stored in it, and these can belong to several key pages. Reading a damaged value returns a `Corruption` error.
- `gluon-fsck --repair` writes tables with the default settings, so it compresses a store that was written without compression. To undo that, open the store with compression off and convert it as above. A program that calls `repair` itself can choose the settings through `RepairOptions::open`.
- The size and speed figures come from one data set and one machine. Other data, larger stores and x86 processors have not been measured with compression on.
