# Compression

Gluon compresses its tables with [simdlz](https://github.com/maxpert/simdlz), a fast block codec in the same class as LZ4. Compression is on by default. Keep the defaults, unless your values do not compress: then turn it off to save memory and CPU.

- [What is compressed](#what-is-compressed)
- [Settings](#settings)
- [Memory](#memory)
- [Changing settings on a store](#changing-settings-on-a-store)

## What is compressed

- **Keys and values.** Indexes, filters, the write-ahead log and the in-memory tables are not compressed.
- **Each block alone.** Blocks are small, so a read unpacks only what it needs. [FORMAT.md](FORMAT.md#5-tables) has the layout. A block of values is stored compressed only if that saves at least one eighth of its length.
- **With a dictionary where it helps,** which is with values that resemble each other, such as JSON records. The writer trains it on the first values of a table. Tables that are written one after the other can share one, but each stores its own copy. A table gets none if it has too few values to train on, or if the dictionary would not pay for itself.

The block cache holds decompressed blocks, so a read that hits it decompresses nothing.

## Settings

These are fields of `Options`. A value out of range makes the open fail with an `InvalidArgument` error that names the field. Each table records what a reader needs, so one store can hold tables written with different settings.

| Option | Default | Range |
|---|---|---|
| `lean_pages` | true | `bool` |
| `compression.codec` | `Simdlz` | `None`, `Simdlz` |
| `compression.bottommost_codec` | `None` (same as `codec`) | `None`, `Some(codec)` |
| `compression.min_value_bytes` | 128 | `64..=65_536` |
| `compression.threads` | 4 | `1..=16` |

- **`compression.codec`** is used for flushes, and for compactions that have older data below their output.
- **`compression.bottommost_codec`** is used when there is nothing below. For example, `Some(Codec::None)` compresses only the upper levels.
- **`compression.min_value_bytes`**: only samples longer than this are used to train a dictionary and to decide whether it pays for itself. Short values that share a block count as one sample. The option does not decide what is compressed.
- **`compression.threads`**: the threads that compress data, shared by flushes and compactions. They are used only with `Background::Threads`, the default. More threads load data faster and use more memory.
- **`lean_pages`** leaves out sequence numbers that no reader can tell apart, when a compaction writes the lowest level. There is rarely a reason to turn it off.

## Memory

Compression memory is part of `Options::memory_budget`:

| Use | Size |
|---|---|
| Flushes and compactions, compression off | about 23.0 MiB |
| Flushes and compactions, compression on, 4 threads | about 39.8 MiB |
| Each open table with a dictionary | at most 64 KiB, once a compressed block in it has been read |

**Raise the budget when you raise a share of it.** It must hold 3 × `memtable_bytes`, `block_cache_bytes` and about 56 MiB. For a 1 GiB cache, set it to 1,280 MiB. More `compression.threads` need more than the 56 MiB. So does a larger `l0_stop_trigger`: from 25 on, each allowed table reserves about 292 KiB, so with the default budget the store opens without dictionaries from 25 to 44, and the open fails from 45. The default budget of 256 MiB has only about 0.2 MiB to spare. If the shares do not fit, the store opens **without dictionaries**: data is still compressed, but less well. If that does not fit either, the open fails with an error that names the budget needed.

`Db::compression_mode` tells you what you got: `Dictionaries`, `NoDictionary` or `Off`.

## Changing settings on a store

Close the store and open it with the new options. New flushes and compactions use them. Existing tables stay readable, and are converted when a compaction rewrites them.

To convert the whole store at once, write something and then call `compact_all`. Without a new write, `compact_all` may leave a fully compacted store as it is. It takes time, and needs free disk space for the new tables beside the old ones.

`gluon-fsck --repair` writes tables with the default settings, so it compresses a store that was written without compression. A program that calls `repair` itself can choose the settings through `RepairOptions::open`.

This example turns compression off. It uses `SimFs`, an in-memory file system.

```rust
// example: settings
use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::SimFs;
use gluon_storage::{Codec, Db, Options};

let mut options = Options::default();
options.compression.codec = Codec::None;
let db = Db::open(Arc::new(SimFs::new()), Path::new("/db"), options).unwrap();
db.put(b"key", b"value").unwrap();
db.compact_all().unwrap();
db.close().unwrap();
```
