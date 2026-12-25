# The Gluon store format

This document specifies every byte Gluon writes to disk. A correct reader can be written from it alone. For what the settings do and which to choose, see [COMPRESSION.md](COMPRESSION.md).

Gluon has not made a release yet. The compatibility promise in [section 7](#7-what-is-frozen-and-compatibility) starts with version 1.0.0.

A store is a directory. New writes go to the [write-ahead log](#4-the-write-ahead-log) and to an in-memory table. When that fills up, it is written out as an immutable [table](#5-tables), and later merged with others. The [manifest](#3-current-and-the-manifest) lists the live tables and says where the log starts.

1. [Conventions](#1-conventions)
2. [The store directory](#2-the-store-directory)
3. [`CURRENT` and the manifest](#3-current-and-the-manifest)
4. [The write-ahead log](#4-the-write-ahead-log)
5. [Tables](#5-tables)
6. [Packed values](#6-packed-values)
7. [What is frozen, and compatibility](#7-what-is-frozen-and-compatibility)
8. [Parameters](#8-parameters)
9. [Why replay is correct](#9-why-replay-is-correct)

## 1. Conventions

- Offsets and sizes are in bytes, offsets from the start of the structure. `0x` marks hexadecimal. `[a, b)` excludes `b`.
- Fixed-width integers are unsigned and **little-endian**. The one exception, the key head, is defined below.
- **varint**: LEB128 of a `u64`, 7 bits per byte, low bits first, at most 10 bytes. It must be canonical: the last byte of a multi-byte varint is not 0, and the 10th byte is at most 1.
- **bytes**: a varint length, then that many bytes.
- `align8(x)` is the next multiple of 8 at or above `x`. `‖` concatenates.
- **"Zero" and "reserved" bytes are written as 0 and checked.** A reader must refuse any other value, unless this file says it ignores the field.
- A broken rule is `Corruption`, unless this file says otherwise. In the log it can also mean a torn tail ([4.4](#44-reading-the-log)). [Section 7.2](#72-newer-older-or-damaged) says when a reader returns `UnsupportedVersion` instead.
- A length, count or offset read from disk is checked before it is used.

**Hash.** `H(bytes, seed)` is XXH3-64 with a 64-bit seed. The seeds are 8 ASCII characters read as a little-endian `u64`:

| Name | ASCII | Used for |
|---|---|---|
| `SEED_TABLE` | `GLNTABLE` | Key hashes (filter, tags) |
| `SEED_WAL` | `GLN-WAL-` | Log segment header checksum; with the segment number and the store key, log record checksums ([4.2](#42-record)) |
| `SEED_WAL_HEAD` | `GLN-WALH` | With the segment number and the store key, log record `head_check` |
| `SEED_FILE` | `GLNFILE-` | `CURRENT`, manifest header, object seed, value pages, large values, dictionaries |

**Limits.**

| | |
|---|---|
| Key | 0 to 1,024 bytes |
| Value | 0 to 67,108,864 bytes (64 MiB) |
| Sequence number | 1 to `MAX_SEQ` = 2^56 − 1. 0 is never given to a write; it appears only in tables ([9.4](#94-the-rewrite-to-sequence-0)) |
| Batch body | 268,435,456 bytes (256 MiB) and 1,048,576 operations |

**Order.** Keys compare as unsigned byte strings. **Internal order** is key ascending, then sequence number descending.

**Key derivatives.** For a key `K`:

- `key_hash(K) = H(K, SEED_TABLE)`.
- `tag(K) = (key_hash(K) × 0x9E3779B97F4A7C15 mod 2^64) >> 56`.
- `head(R)`, for the part `R` of a key after a prefix: the first 4 bytes of `R`, zero padded at the end, read as a **big-endian** `u32`, XOR `0x80000000`; the result is stored little-endian. The pad value for an unused head is `0x7FFFFFFF` (bytes `FF FF FF 7F`).

## 2. The store directory

A name with a number has exactly 16 lowercase hexadecimal digits, written `{n}` below. Tables, segments and manifests draw their numbers from one counter, so no two share a number. The counter is `NextFile` in the manifest. It may be behind: a writer starts above it and above every number present in the directory, `wal/` and the tables of `lost/`.

**The number limit.** A file number is at least 1, or 0 where this document says "none", and below `NUMBER_LIMIT` = 2^63 − 1. In the manifest ([3.3](#33-manifest-record)), `CURRENT` or a segment header ([4.1](#41-segment-header)), a number at or above the limit breaks a rule, after the check for a newer version. A name that holds one, here, in `wal/` or in `lost/`, is not one of Gluon's: it is "any other name" below. A writer hands out a number only if the next one is below the limit too, since it records that one as `NextFile`. An open for writing takes at least two numbers. If they are not left, it returns `Corruption` before it changes the log, a table, the manifest or `CURRENT`. A read-only open takes none and still works.

| Name | Content |
|---|---|
| `CURRENT` | Names the live manifest ([3.1](#31-current)) |
| `MANIFEST-{n}` | The list of tables and the log floor ([3.2](#32-manifest-header)) |
| `wal/{n}.log` | A log segment ([section 4](#4-the-write-ahead-log)) |
| `{n}.gtb` | A table ([section 5](#5-tables)) |
| `build-{n}.gtb` | A table a flush, a compaction or a repair is writing. No manifest names one |
| `LOCK` | Empty. An open store, also a read-only one, holds an exclusive advisory lock (`flock`) on it. Never deleted |
| `RESERVE` | Zeros that hold disk space for recovery on a full disk. Its content is never read and its size has no meaning. It may be absent |
| `lost/` | Files set aside, never read as data and never deleted by the engine |

- **`lost/`** holds tables the manifest does not list (`{n}.gtb`), damaged segments, segments of another store and long ones with a bad header ([4.4](#44-reading-the-log)) (`{n}.log`), and files that repair replaced (also `MANIFEST-{n}`). If a name is taken, `.1`, `.2` and so on is added. An unlisted table that `lost/` already holds, equal but for its `object_id`, nonce and checksums, is deleted instead. So is a segment, but for a damaged one of this store, that `lost/` already holds byte for byte.
- **`lost/{w}.repair-floor`** is an empty marker that repair writes before it commits, when segment `w`, the new log floor, has a link to the old log that a reader could follow. Only a repair that rebuilds the manifest uses it: it must not replay across the link into segment `w`. A marker is ignored while a live manifest has a log floor below `w`.
- **`build-{n}.gtb`**: a flush, a compaction, a repair and an open whose replay writes tables give each table this name, sync it, and once the last one is written rename them all to `{n}.gtb`, sync the directory and then write the manifest edit (an open or a repair: its new manifest) that lists them. So a killed process leaves a finished table that no manifest lists, which the next open moves to `lost/`, only if it dies between a step's first rename and that edit. A repair killed between its new `CURRENT` and the end leaves the tables it replaced, which the next open moves to `lost/` as well. Any other kill adds no table to `lost/`.
- **Leftovers of a crash**: `build-{n}.gtb`, `CURRENT.tmp`, `RESERVE.tmp`, `LOST.tmp`, `wal/{n}.seal`. A reader ignores them; a writer removes them at open, a `build-{n}.gtb` only after it has switched to its new manifest, so an open that fails on damage leaves it.
- **No `CURRENT`**: the directory is a new store, unless it holds a table or a segment longer than its 64-byte header. Then the store has lost its `CURRENT`: an open returns `Corruption` and deletes nothing, whether or not a record in the segment verifies. This works because a writer appends no record before its first `CURRENT` is durable. A newer segment or manifest is refused with `UnsupportedVersion` before anything is deleted; with no manifest, a segment's records are judged by the key in its own header.
- **No `LOCK`**: an open for writing creates it. A read-only open does not, and returns `InvalidArgument`.
- **A manifest that `CURRENT` does not name**: its content is never used. An open for writing deletes it. With no `CURRENT`, and in repair, it is first read to refuse a newer version with `UnsupportedVersion`; an open with no `CURRENT` leaves one it could not read in place.
- **Any other name** is ignored and left in place.

## 3. `CURRENT` and the manifest

### 3.1 `CURRENT`

Exactly 43 bytes of ASCII, two lines:

| Offset | Size | Content |
|---|---|---|
| 0 | 26 | `MANIFEST-{n}` and `\n` |
| 26 | 17 | `H(bytes 0..26, SEED_FILE)` as 16 lowercase hexadecimal digits, and `\n` |

It is replaced by a rename of the synced `CURRENT.tmp`, after the manifest it names and that manifest's directory entry are synced.

### 3.2 Manifest header

64 bytes:

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0x00 | 8 | magic | `GLUONMAN` |
| 0x08 | 4 | version | 2 |
| 0x0C | 4 | required features | 0. Bits a reader must understand |
| 0x10 | 8 | number | The number in the file name |
| 0x18 | 8 | nonce | Any value. Seeds the records' checksums |
| 0x20 | 4 | optional features | Written as 0. Bits a reader may ignore ([7.4](#74-adding-a-feature)) |
| 0x24 | 20 | reserved | 0 |
| 0x38 | 8 | checksum | `H(bytes 0x00..0x38, SEED_FILE)` |

Version 1 is a pre-release format. It is refused with `UnsupportedVersion`, and there is no migration.

### 3.3 Manifest record

Records follow the header back to back, with no padding.

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0x00 | 4 | `len` | Payload length |
| 0x04 | 1 | type | 1 (version edit) |
| 0x05 | 3 | reserved | 0 |
| 0x08 | 8 | index | 0 for the first record, then +1 each |
| 0x10 | 8 | `hcheck` | `H(bytes 0x00..0x10, nonce)` |
| 0x18 | 8 | `pcheck` | `H(payload, hcheck)` |
| 0x20 | `len` | payload | One edit |

An **edit** is a list of fields that fills the payload exactly. It applies as a whole or not at all. Each field is a `u8` tag, then:

| Tag | Name | Content |
|---|---|---|
| 1 | `LogNumber` | `u64`: the log floor. Segments below it hold nothing the tables do not. 0: none |
| 2 | `NextFile` | `u64`: the next file number. 0: none, as when the field is absent |
| 3 | `LastSeq` | `u64`: the last sequence number given to an operation below the log floor, or a later one |
| 4 | — | Reserved. Never written; `Corruption` |
| 5 | `RemoveTable` | `u8` level, `u64` number |
| 6 | `Identity` | `[16]` `store_uuid` (its first 8 bytes are the log's [store key](#41-segment-header)), `u32` `origin_shard`, `u32` 0, `u64` writer epoch (written as 0) |
| 7 | `AddTable` | A table without range tombstones, below |
| 8 | `AddTableRd` | A table with range tombstones: tag 7's fields, then five more |

| Tags | Field | Type | Meaning |
|---|---|---|---|
| 7, 8 | level | `u8` | 0 to 31 |
| 7, 8 | number | `u64` | The table's file number |
| 7, 8 | pages | `u32` | The file is `pages × 4,096` bytes |
| 7, 8 | nonce | `u64` | As in the table's footer |
| 7, 8 | `store_uuid` | `[16]` | As in the table's footer |
| 7, 8 | `origin_shard` | `u32` | As in the table's footer |
| 7, 8 | smallest | bytes | Lower bound of the table's range, inclusive |
| 7, 8 | largest | bytes | Upper bound |
| 7, 8 | `min_seq` | `u64` | As in the footer |
| 7, 8 | `max_seq` | `u64` | As in the footer |
| 7, 8 | entries | `u64` | As in the footer |
| 8 | `bound_flags` | `u8` | What `largest` means: 0 inclusive, 1 exclusive, 2 unbounded (`largest` is empty) |
| 8 | `rd_fragments` | `u32` | As in the footer |
| 8 | `rd_min_seq` | `u64` | As in the footer |
| 8 | `rd_max_seq` | `u64` | As in the footer |
| 8 | `rd_covered` | `u64` | A hint for choosing compactions. Any value |

With tag 7, `smallest` and `largest` are the footer's, and `largest` is inclusive. With tag 8, the range covers both the entries and the tombstones: `smallest` is the lower of the first key and the first tombstone's start. The upper bound is unbounded if the last tombstone is; the last tombstone's end, exclusive, if that end is above the last key or there are no entries; and the last key, inclusive, otherwise. A reader compares the record with the footer when it loads the table, and any difference is `Corruption`.

**Rules.**

- Record 0 starts with `Identity`, which appears nowhere else. Record 0 is a snapshot of the whole state.
- `LogNumber`, `NextFile` and the table numbers of tags 5, 7 and 8 are below `NUMBER_LIMIT` ([section 2](#2-the-store-directory)), and a table number is not 0. Otherwise the manifest is `Corruption`.
- `NextFile` never decreases. `LastSeq` is at most `MAX_SEQ`, and no edit leaves it lower than before.
- `AddTable` names a table that no level lists. `RemoveTable` names one listed at that level.
- `min_seq ≤ max_seq ≤ MAX_SEQ`. No listed table has a `max_seq` or `rd_max_seq` above both the final `LastSeq` and the last sequence number in the log.
- Tag 7: `smallest ≤ largest`. Tag 8: `smallest ≤ largest` with `bound_flags` 0, `smallest < largest` with 1, and `largest` empty with 2. `bound_flags` above 2 is `Corruption`.
- Tag 8: `rd_fragments ≥ 1` and `1 ≤ rd_min_seq ≤ rd_max_seq ≤ MAX_SEQ`. If `entries` is 0, then `min_seq` and `max_seq` are 0 and `bound_flags` is not 0.
- Level 0 tables may overlap; a higher file number is newer. In each deeper level the tables' ranges do not overlap. For any key, data in a lower-numbered level is newer than data in a higher-numbered one.
- A new manifest may carry a second record that adds and removes the same tables. It names replaced tables whose files may still exist, so that the next open may delete them. A file with no such record goes to `lost/`.

### 3.4 Reading the manifest

Read records from offset 64. At offset `pos`, a frame is **authentic** if 32 bytes remain and `hcheck` verifies.

1. **Authentic:** first check the type (unknown: `UnsupportedVersion`), the reserved bytes and the index (`Corruption`), whatever the payload looks like.
2. **Then the payload:** if it is whole and `pcheck` is right, apply the edit. An unknown tag is `UnsupportedVersion`, and any broken rule is `Corruption`. Otherwise the record is a torn tail if it reaches the end of the file (`pos + 32 + len ≥ file length`), else `Corruption`.
3. **Not authentic:** `Corruption` if an authentic frame with an index above the expected one starts at any later byte offset, otherwise a torn tail.

Before returning `Corruption` for a record, look through the rest of the file, from that record on, for an authentic frame with an unknown type, or one with a right `pcheck` and an unknown tag. If there is one, refuse with `UnsupportedVersion` ([7.2](#72-newer-older-or-damaged)). An accepted limit of this search: it may miss a record that lies inside the extents claimed by two damaged records before it. Only a crafted file or a writer bug can produce that.

At a torn tail the state is that of the records before it. If record 0 is not valid, the manifest is `Corruption`. Damage at the end of the file that leaves no later authentic frame cannot be told from a torn tail.

A writer never appends to a manifest it recovered: each open for writing starts a new one.

## 4. The write-ahead log

### 4.1 Segment header

64 bytes:

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0x00 | 8 | magic | `GLUONWAL` |
| 0x08 | 4 | version | 2 |
| 0x0C | 4 | flags | 0 |
| 0x10 | 8 | number | The number in the file name, not 0 |
| 0x18 | 8 | `prev` | The segment before this one, below `NUMBER_LIMIT`, or 0 for none |
| 0x20 | 8 | `prev_end` | The offset where the records of `prev` end. 0 if `prev` is 0 |
| 0x28 | 8 | `first_seq` | The sequence number of the first operation here. 1 to `MAX_SEQ` + 1 |
| 0x30 | 8 | `store_key` | The store's key, below |
| 0x38 | 8 | checksum | `H(bytes 0x00..0x38, SEED_WAL)` |

**Store key.** `store_key` is the first 8 bytes of the store's `store_uuid`, read as a little-endian `u64`; so 0x30 holds those 8 bytes unchanged. Every segment of a store carries the same key. It also seeds the checksums of every record ([4.2](#42-record)). The header's own checksum does not depend on it, so a header can be checked before the key is known. A header that verifies but has another key is another store's.

A reader takes the key from the `store_uuid` in the manifest's `Identity`, never from the segment it is judging. Without a manifest, the key can be learned from the `store_uuid` in a table's footer or, if there is no table, from a segment header. A repair that rebuilds the manifest and finds no table keeps the segments' key as the first 8 bytes of the `store_uuid` it writes, and draws the other 8 anew. How repair chooses when the files name several stores is not part of the format.

In segment `F`, the log floor, `prev`, `prev_end` and `first_seq` need not match any other segment, but `prev` is still below the limit. Repair can write a `prev_end` past the end of `prev` on purpose, so that nothing replays across the link.

**The number limit.** A header that verifies with the store's key and has a `prev` at or above `NUMBER_LIMIT` is `Corruption` wherever the segment is, on the chain or off it, with or without `paranoid_checks`. If the segment holds a record of a newer version, it is `UnsupportedVersion`. A `number` at or above the limit is never the one in the file name, so it makes the segment unusable like any other wrong number ([4.4](#44-reading-the-log)).

A header with version 1 and a right checksum is a pre-release format and is refused with `InvalidArgument`.

### 4.2 Record

Records follow the header back to back, with no padding. `N` is the segment's number, **taken from the file name**, and `store_key` is the key of the store being read, not the one in the segment's header. So a record can be judged even if that header is bad or names another store, and a copy of another store's or another segment's record does not verify. Only a copy of a record of this same segment does, or one made with this store's key, for example inside a value written to the segment.

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0x00 | 4 | `body_len` | At most 268,435,456, if the version, kind and flags are the ones below |
| 0x04 | 1 | version | 2 |
| 0x05 | 1 | kind | 1 (batch) |
| 0x06 | 2 | flags | 0 |
| 0x08 | 8 | `seq` | The sequence number of operation 0 |
| 0x10 | 4 | `synced_end` | A sync had made the segment durable up to this offset when the record was written |
| 0x14 | 4 | `head_check` | Low 32 bits of `H(bytes 0x00..0x14, SEED_WAL_HEAD XOR N XOR store_key)` |
| 0x18 | 8 | checksum | `H(bytes 0x00..0x18 ‖ body, SEED_WAL XOR N XOR store_key)` |
| 0x20 | `body_len` | body | [4.3](#43-batch-body) |
| 0x20 + `body_len` | 8 | link | `H(the 8 checksum bytes, L)`. `L` is the link of the record before, or the segment header's checksum for the first record |

A record starts at an offset of at most 2^32 − 1. It is **good** if it is whole and:

- `head_check`, checksum and link verify;
- the version, kind and flags are the ones above;
- `seq` is the segment's `first_seq` for the first record, and otherwise follows the last operation of the record before;
- `synced_end` is at least 64, at most the record's own offset, and not below that of the record before;
- the body is valid and holds at least one operation, and the last operation's sequence number is at most `MAX_SEQ`.

Check `head_check` first: `body_len` is not to be trusted before it verifies.

### 4.3 Batch body

A `u32` operation count (at most 1,048,576), then the operations. They fill the body exactly. Operation `i`, counted from 0, has sequence number `seq + i`.

| Operation | Bytes |
|---|---|
| Put | `u8` 1, varint keyspace, varint key length, varint value length, key, value |
| Delete | `u8` 2, varint keyspace, varint key length, key |
| Range delete | `u8` 3, varint keyspace, varint start length, varint end length, start, end |

- The keyspace is 0.
- A range delete covers `[start, end)`. End length 0 means no upper bound. Otherwise `start < end`. Both are at most 1,024 bytes.

### 4.4 Reading the log

The floor `F` is the manifest's `LogNumber`. The store key comes from the manifest's `store_uuid`, and every record is judged with it. A segment is **usable** if its header keeps every rule of [4.1](#41-segment-header) and it holds that key. A store with no `CURRENT` has no log to read: see [section 2](#2-the-store-directory).

1. **Find the tail:** the highest-numbered usable segment, at or above `F`.
2. **Walk back** along `prev` until segment `F`. (If `F` is 0, until `prev` is 0.) Each `prev` must be lower than the segment that names it, at or above `F`, present and usable. Otherwise the store is `Corruption`, also when the segment is another store's. Do not follow the `prev` of segment `F`. The segments found are the **chain**.
3. **Read forward** from the oldest. Every segment but the tail must hold good records from offset 64 to exactly the `prev_end` in the next segment's header, and the next segment's `first_seq` must be the next sequence number. Otherwise the store is `Corruption`.
4. **In the tail**, read good records up to the first bad one or the end of the file. What follows is not part of the log.
5. **Compare with the manifest.** The log must reach `LastSeq`: the last sequence number before the end of the log (the tail's `first_seq` − 1 if the tail has no record) is not below it. If `F` is not 0, segment `F` must exist and be usable; otherwise the store is `Corruption`, with or without `paranoid_checks`. If `F` is 0 and there is no usable segment, some listed table must hold `LastSeq`, unless it is 0. Otherwise the store is `Corruption`.

**Newer versions.** A segment header with a right magic and checksum and an unknown version or flag is `UnsupportedVersion` whatever its key, on the chain or off it. For records: where steps 3 and 4 stop at a bad record, first look at that record and through what follows it (in step 3, up to `prev_end`) for an authentic record with an unknown value ([7.2](#72-newer-older-or-damaged)). If the bad record's header verifies, what follows starts at the end it gives, otherwise at the next byte. If there is such a record, refuse with `UnsupportedVersion`. Do the same in every segment off the chain, also below `F`. A newer record of another store does not verify with this store's key, so it is not found and refuses nothing. Two accepted limits of this search, which only a crafted file or a writer bug can meet: it may miss a record that lies inside the extents claimed by two damaged records before it, and it does not look inside the extent claimed by a bad record whose header verifies.

**Torn or damaged.** A write cut off by a crash also leaves a bad record in the tail. A bad record at offset `D` is proven **damaged** if some record `V` later in the segment verifies on its own (`head_check` and checksum; its link cannot be checked), has the version, kind and flags above, has a `seq` not below the one expected at `D`, and has `D < synced_end ≤` its own offset. The bad record had then been synced. If the header at `D` verifies, `V` lies at or after the end it gives.

A segment off the chain that is not usable is damaged if it holds a record that verifies on its own with the store's key, has the version, kind and flags above, has a `seq` from 1 to `MAX_SEQ`, and has `64 ≤ synced_end ≤` its own offset. That is so even if its header names another store: the records decide whose it is. This covers segments above the tail, below it, and below `F`. Where the chain needs a segment, one that is not usable is always `Corruption`.

With `paranoid_checks` (the default), damage fails the open with `Corruption`. Without it, an open for writing copies the damaged segment to `lost/`, and if the segment is the tail, the log ends at `D`.

**Off the chain.** No other segment is read as data, whether it is unlinked, below `F` or from another store. After an open for writing has switched to its new manifest, it clears them:

- **Another store's segment** (its header verifies with another key, and it holds no such record of this store) is moved to `lost/`, never deleted while it is the only copy.
- **A segment with a bad header that is longer than 64 bytes**, and holds no such record, is moved to `lost/` the same way. A crash while a segment is created leaves at most a header, so a longer one held something else.
- **A segment it could not read**, if that did not already fail the open, stays in place, and so does every segment below it that would be deleted.
- **Every other one** is deleted, a damaged one after its copy in `lost/` is durable.

So a reader can find such segments in `wal/` at any time, and must ignore them.

A writer never appends to a segment it recovered. It writes the good part to a new file, syncs that and renames it over the segment, then starts a new segment that links to it.

## 5. Tables

A table is a whole number of 4,096-byte pages. Page `p` starts at byte `4,096 × p`. A table is never changed once written.

| Region, in order | Pages | Trailer |
|---|---|---|
| Groups: key pages, and the value pages next to them | `[0, group_pages)` | Key pages only |
| Large values | `large_pages` | Directory pages only |
| Dictionaries | `dict_pages` | No |
| Filter | `filter_planes × filter_pages_per_plane` | Yes |
| Range tombstones | `rd_pages` | Yes |
| Get map | `ilv_map_pages` | Yes |
| Index: level 0 first, the root last | `index_pages` | Yes |
| Footer | 1 | Yes |

There are two layouts for values that do not fit in key pages, chosen per table: **runs** and **interleaved** (footer flag bit 1).

### 5.1 Page trailer and object seed

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0xFE8 | 8 | `object_id` | The table's file number |
| 0xFF0 | 4 | `page_no` | The page's number in the file |
| 0xFF4 | 1 | page type | Below |
| 0xFF5 | 1 | codec | 0, except on key pages ([5.4](#54-key-page)) |
| 0xFF6 | 2 | dictionary slot | 0, except on key pages |
| 0xFF8 | 8 | checksum | `H(bytes 0x000..0xFF8, object seed)` |

The codec names how the page's values are packed: 0 not at all, 4 as [section 6](#6-packed-values) says. Codec 1 is a pre-release format and is never used again, nor is its bit in the footer's `codec_mask`. Codecs 2 and 3 are reserved.

The payload is `[0, 0xFE8)`, 4,072 bytes. Page types: 1 key, 2 index, 3 filter, 5 large-value directory, 6 footer, 9 range tombstones, 10 get map. Type 4 is reserved.

The **object seed** is `H(store_uuid ‖ origin_shard ‖ object_id ‖ nonce, SEED_FILE)` over 36 bytes: 16, `u32`, `u64`, `u64`. A page from another table or store therefore fails its checksum.

### 5.2 Footer

The last page, type 6. Read it first, with the identity and page count from the manifest.

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0x00 | 8 | magic | `GLUONTB2` |
| 0x08 | 4 | version | 3 |
| 0x0C | 4 | flags | Bit 0 `HAS_RANGE_DELS`, bit 1 `ILV_TABLE` (interleaved), bit 2 `FORM`, bit 3 `SETTLED`. Others 0 |
| 0x10 | 8 | `object_id` | These four equal the manifest's |
| 0x18 | 8 | `nonce` | |
| 0x20 | 16 | `store_uuid` | |
| 0x30 | 4 | `origin_shard` | |
| 0x34 | 4 | `key_pages` | At least 1 |
| 0x38 | 4 | `group_pages` | `key_pages` to `65 × key_pages` |
| 0x3C | 4 | `large_first` | `group_pages` |
| 0x40 | 4 | `large_pages` | |
| 0x44 | 12 | reserved | 0 |
| 0x50 | 4 | `filter_first` | `group_pages + large_pages + dict_pages` |
| 0x54 | 4 | `filter_pages_per_plane` | `ceil(filter_blocks / (126 × filter_planes))` |
| 0x58 | 4 | `filter_blocks` | At least 1 |
| 0x5C | 4 | `filter_millibits_per_key` | What the writer used. Informative |
| 0x60 | 1 | `filter_planes` | 1, 2 or 4 |
| 0x61 | 1 | `filter_hash` | 1 (`key_hash`) |
| 0x62 | 1 | `index_levels` | At least 1 |
| 0x63 | 1 | reserved | 0 |
| 0x64 | 4 | `index_first` | `filter_first + filter_planes × filter_pages_per_plane + rd_pages + ilv_map_pages` |
| 0x68 | 4 | `index_pages` | At least `index_levels` |
| 0x6C | 4 | `index_root` | `index_first + index_pages − 1`, and the page before the footer |
| 0x70 | 8 | `entries` | `key_pages` to `256 × key_pages` |
| 0x78 | 8 | `distinct_keys` | 1 to `entries` |
| 0x80 | 8 | `tombstones` | At most `entries`. Point tombstones |
| 0x88 | 8 | `min_seq` | The smallest stored sequence number |
| 0x90 | 8 | `max_seq` | An upper bound on the entries' **original** sequence numbers, before any rewrite to 0. At most `MAX_SEQ`, not below `min_seq` |
| 0x98 | 8 | `raw_key_bytes` | Sum of the entries' key lengths. At most `entries × 1,024` |
| 0xA0 | 8 | `raw_value_bytes` | Sum of the entries' stored value lengths |
| 0xA8 | 2 | `smallest_len` | At most 1,024 |
| 0xAA | 2 | `largest_len` | At most 1,024 |
| 0xAC | 2 | `tcp_len` | Length of the common prefix of smallest and largest |
| 0xAE | 2 | reserved | 0 |
| 0xB0 | 8 | `run_value_bytes` | Bytes of values of kinds 4 and 5. At most `(group_pages − key_pages) × 4,096`, and 0 exactly when that is 0 |
| 0xB8 | 8 | `large_value_bytes` | Bytes of large values. At most `large_pages × 4,096`, and 0 exactly when that is 0 |
| 0xC0 | 2 | `inline_max` (`C`) | At most 2,048 |
| 0xC2 | 2 | `old_inline_max` (`O`) | At most `C` |
| 0xC4 | 4 | `rd_pages` | 0xC4 to 0xE8 are 0 without `HAS_RANGE_DELS` ([5.9](#59-range-tombstones)) |
| 0xC8 | 4 | `rd_fragments` | |
| 0xCC | 4 | `rd_seqs` | |
| 0xD0 | 8 | `rd_min_seq` | |
| 0xD8 | 8 | `rd_max_seq` | |
| 0xE0 | 8 | `rd_key_bytes` | Sum of the start and end lengths |
| 0xE8 | 4 | `dict_first` | `group_pages + large_pages`, or 0 if `dict_pages` is 0 |
| 0xEC | 4 | `dict_pages` | At most 128 |
| 0xF0 | 1 | `dict_count` | At most 8, and 0 exactly when `dict_pages` is 0 |
| 0xF1 | 1 | `codec_mask` | Bit 4: some key page has codec 4. Others 0 |
| 0xF2 | 2 | reserved | 0 |
| 0xF4 | 4 | `ilv_map_pages` | At most `key_pages`, and not 0 exactly when `ILV_TABLE` is set |
| 0xF8 | 8 | `packed_raw_bytes` | Sum of the packed values' unpacked lengths. 1 to `entries × 65,536` if `codec_mask` is not 0 |
| 0x100 | 1,024 | smallest | The first entry's key, then zeros |
| 0x500 | 1,024 | largest | The last entry's key, then zeros. Not below smallest |
| 0x900 | 16 × `dict_count` | dictionary directory | [5.11](#511-dictionaries) |
| 0x980 | 8 | `form` | Not 0 exactly when `FORM` is set |
| … | to 0xFE8 | reserved | 0 |

- `FORM`: a compaction wrote the table, and `form` is a hash of the options that shaped its bytes. A reader compares it only with a hash of its own; any other value, like no `FORM`, means that it does not know how the table was written. It decides whether a compaction may move the table to the next level instead of rewriting it, and nothing a read returns.
- `SETTLED`: the table was written with no table below it, and with no reader at a sequence number below its newest. Only with `FORM`, `distinct_keys` equal to `entries`, `tombstones` 0 and no `HAS_RANGE_DELS`. A table in the lowest level need not have it: a compaction may move one there as it is, with its sequence numbers, and `compact_all` rewrites it later.
- With `entries` 0, neither is set.
- `run_value_bytes + large_value_bytes ≤ raw_value_bytes`.
- If `codec_mask` is 0, `dict_first`, `dict_pages`, `dict_count` and `packed_raw_bytes` are 0.

Version 2 is a pre-release format, refused like version 1 of the manifest.

**A table with only range tombstones** has `entries` = 0. `HAS_RANGE_DELS` is set, `rd_pages` = `index_first` = pages − 1, and the range-tombstone section starts at page 0. All other fields from 0x34 are 0, except `C`, `O` and the `rd_` fields.

### 5.3 Where a value is

Every entry has a **kind**:

| Kind | Name | Value |
|---|---|---|
| 0 | Value | In the key page's value heap. May be empty |
| 1 | Tombstone | None: the key is deleted |
| 2 | Packed value | As kind 0, compressed ([section 6](#6-packed-values)) |
| 3 | Large value | A reference in the value heap ([5.6](#56-large-values)) |
| 4 | Run value | In value pages, 1 to 65,536 bytes |
| 5 | Packed run value | As kind 4, compressed, 2 to 65,535 bytes |

An entry's inline limit is `O` if it has the same key as the entry before it, otherwise `C`. The limit applies to the **stored** length. Kinds 0 and 2 are at most the limit; kinds 4 and 5 are above it. Kinds 6 and 7 are `Corruption`.

### 5.4 Key page

Type 1. It holds 1 to 256 entries in internal order.

**Header, 128 bytes:**

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0x00 | 1 | layout | 2 |
| 0x01 | 1 | page kind | 0. (1 on an index page) |
| 0x02 | 2 | flags | Below |
| 0x04 | 2 | `n` | Entries, 1 to 256 |
| 0x06 | 2 | `cp_len` | Length of the common prefix of the first and last key |
| 0x08 | 1 | `seq_w` | 0, 1, 2, 4 or 8: the smallest that holds `seq_max − seq_base` |
| 0x09 | 1 | index level | 0 |
| 0x0A | 2 | `seq_off` | Section offsets, below |
| 0x0C | 2 | `vend_off` | |
| 0x0E | 2 | `kheap_off` | |
| 0x10 | 2 | `kheap_len` | At least `cp_len` |
| 0x12 | 2 | `vheap_off` | |
| 0x14 | 2 | `vheap_len` | |
| 0x16 | 2 | `run_pages` | Value pages directly after this page, at most 64. `page_no + run_pages < group_pages` |
| 0x18 | 8 | `seq_base` | The smallest sequence number on the page |
| 0x20 | 8 | `seq_max` | The largest. At most `MAX_SEQ` |
| 0x28 | 4 | `aux` | Low 32 bits of the page's dictionary id, or 0 without a dictionary |
| 0x2C | 2 | `rend_off` | |
| 0x2E | 2 | `rhash_off` | |
| 0x30 | 16 | `prefix16` | The first 16 bytes of the common prefix, zero padded |
| 0x40 | 64 | hints | 16 × `u32`: hint `j` is the stored head of the last entry of block `j`; pad heads after the last block |

**Flags.** Each is set exactly when its condition holds.

| Bit | Name | Condition |
|---|---|---|
| 0 | `UNIQUE_KEYS` | No entry after the first has `SAME_KEY` |
| 1 | `ALL_PLAIN` | Every entry is of kind 0 and has at least 4 key bytes after the prefix |
| 2 | `CONT_PREV` | The first key is the last key of the key page before |
| 3 | `CONT_NEXT` | The last key is the first key of the next key page |
| 4 | `HAS_TOMBSTONE` | Some entry is of kind 1 |
| 5 | `HAS_LARGE` | Some entry is of kind 3 |
| 6 | `HAS_RUN` | Some entry is of kind 4 or 5 |
| 7 | `ILV` | The footer has `ILV_TABLE` |
| 8 | `NO_VEND` | The page has no `vend` column. Allowed only if `vheap_len` is 0. This is the writer's choice: a page may have an empty value heap and a `vend` column of zeros |
| 9–15 | | 0 |

**Blocks.** From 0x80, one block of 128 bytes per 16 entries, `ceil(n / 16)` in all:

| Offset | Size | Lane | Unused lanes |
|---|---|---|---|
| 0x00 | 16 × 4 | `head` of the key after the prefix | Pad head |
| 0x40 | 16 × 1 | `tag` of the whole key | 0 |
| 0x50 | 16 × 2 | `kend`: where the key's bytes in the key heap end | `kheap_len` |
| 0x70 | 16 × 1 | `kinds` | 0 |

The `kinds` byte: bits 0–2 are the kind; bits 3–5 are 4 minus the number `v` of key bytes in the head (0 to 4); bit 6 is 0; bit 7 is `SAME_KEY`, set exactly when the key equals that of the entry before. On entry 0 it equals `CONT_PREV`.

**Sections** follow the blocks in this order. Each starts at `align8` of the end of the section before it, so every offset is fixed by the header and a reader refuses any other. An absent section has offset 0 and takes no space. Bytes between sections, and from the last one to 0xFE8, are 0.

| Section | Size | Present | Content |
|---|---|---|---|
| seq | `n × seq_w` | `seq_w` > 0 | `seq − seq_base`, little-endian |
| `vend` | `n × 2` | Without `NO_VEND` | Where each value ends in the value heap |
| `rend` | `n × 4`, plus 8 on an interleaved page | `HAS_RUN` | Where each value ends in the page's run bytes, then the interleaved head |
| key heap | `kheap_len` | Always | The common prefix, then the key suffixes |
| value heap | `vheap_len` | Always | Values of kinds 0 and 2, references of kind 3 |
| `rhash` | 8 per value page | `HAS_RUN` | `H(value page, SEED_FILE)` over all 4,096 bytes |

The heaps have an offset even when they are empty.

- **Key** `i` is the common prefix, then the first `v` bytes of the head (undoing the XOR and byte order), then `key heap[kend[i−1] .. kend[i]]`, with `kend[−1]` = `cp_len`. The head's other bytes are 0. If `v < 4` the suffix is empty. The last `kend` is `kheap_len`.
- **`vend`** and **`rend`** never decrease and start from 0. The last `vend` is `vheap_len`. The last `rend` is at most 262,144.
- **Steps.** `vend[i] − vend[i−1]` is the stored length for kinds 0 and 2, 16 for kind 3 and 0 for the others. `rend[i] − rend[i−1]` is the stored length for kinds 4 and 5 and 0 for the others.
- **Codec.** The trailer's codec is 4 exactly when some entry is of kind 2 or 5, and then `codec_mask` has bit 4. The trailer's dictionary slot is at most `dict_count`; 0 means none. With codec 0, the slot and `aux` are 0.

**Across key pages.** The first page has no `CONT_PREV`, the last no `CONT_NEXT`; a page's `CONT_NEXT` equals the next page's `CONT_PREV`. Internal order holds across pages. The totals equal the footer's.

### 5.5 Value pages

Value pages hold value bytes only and have no trailer. `rhash` in the key page covers them.

**Runs layout.** `run_pages = ceil(rend[n−1] / 4,096)`, and is 0 exactly without `HAS_RUN`. The run is the `run_pages` pages after the key page. Value `i` is bytes `rend[i−1] .. rend[i]` of it. The rest of its last page is 0. `rhash` has one entry per page.

**Interleaved layout.** Values are packed without gaps across the table, so a key page's first value may start in a page written before the key page. On a key page `p` with `HAS_RUN`, 8 bytes follow `rend`:

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0 | 4 | `base` | The page where this key page's values start |
| 4 | 2 | `head` | The offset in `base` where they start. Below 4,096 |
| 6 | 2 | reserved | 0 |

- `covered = ceil((head + rend[n−1]) / 4,096)`, at most 64. `rhash` has `covered` entries.
- If `head` is 0, then `base = p + 1`, the covered pages are `base .. base + covered`, and `run_pages = covered`.
- If `head` is not 0, then `1 ≤ p − base ≤ 16`. The covered pages are `base`, then `p + 1`, `p + 2` and so on, and `run_pages = covered − 1`.
- Value `i` is bytes `head + rend[i−1] .. head + rend[i]` of the covered pages in that order.
- If `head` is not 0, the values start exactly where those of the key page before (the nearest with `HAS_RUN`) end. Every key page that covers a page has the same `rhash` for it.
- A value page is 0 after the last value byte in it.
- Without `HAS_RUN`, `run_pages` is 0 and the 8 bytes are absent.

### 5.6 Large values

A value of 65,537 to 67,108,864 bytes is stored in the large-value region and is never packed. Its slot in the value heap is 16 bytes:

| Offset | Size | Field |
|---|---|---|
| 0 | 4 | `first_page`, relative to `large_first` |
| 4 | 4 | `len`, the value's length |
| 8 | 8 | `check` = `H(all directory entries in order, SEED_FILE)` |

The value is cut into `S = ceil(len / 65,536)` segments. Its extent is `ceil(S / 509)` directory pages, then the segments. Each segment is padded with zeros to whole pages; only the last can be short.

A directory page has type 5. It holds up to 509 `u64` entries, zeros to 0xFE8, then the trailer. Entry `i` is `H(segment i with its padding, SEED_FILE)`. Segments have no trailer.

Extents lie inside the region, and together fill it without gaps or overlaps.

### 5.7 Index pages

Type 2. An index page has the key page's format with these differences:

- The page kind is 1 and the index level is the page's level. Flag bits 7 and 8 are 0. The trailer's codec and dictionary slot are 0.
- Each entry stands for one child page: its key and sequence number are those of the **last** entry under the child. All entries are of kind 0. The inline limits `C` and `O` do not apply.
- There is no run: `run_pages`, `rend_off` and `rhash_off` are 0, and the bound on `page_no + run_pages` does not apply.
- `aux` is the page number of the first child. For level 0, the first page's `aux` is 0. For a higher level, the first page's `aux` is the first page of the level below, and the pages of a level cover the level below in order.

**Level 0** points to key pages. Its values are 2 bytes:

| Offset | Size | Field |
|---|---|---|
| 0 | 1 | The child's `run_pages` |
| 1 | 1 | `ceil(vheap_off / 64)` of the child: how many 64-byte lines come before its value heap. 1 to 64 |

Child `i` is page `aux + i + (sum of run_pages of children 0 to i − 1)`. The children and their value pages fill `[0, group_pages)` in order.

**Higher levels** point to index pages. Their values are empty, and child `i` is page `aux + i`. The levels are contiguous, level 0 first; the root is the only page of the last level.

Each level is in internal order as a whole, and `SAME_KEY`, `CONT_PREV` and `CONT_NEXT` follow the key-page rules across its pages. The root's last key is the footer's largest.

To find a key at sequence number `s`, take at each level the first entry not below `(key, s)` in internal order.

### 5.8 Filter pages

Type 3. A split-block Bloom filter over the distinct keys. A block is 8 `u32` words, stored in `P = filter_planes` parts of `32 / P` bytes.

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0x00 | 1 | layout | 2 |
| 0x01 | 1 | hash | 1 |
| 0x02 | 1 | planes | `P` |
| 0x03 | 1 | plane | This page's plane, 0 to `P − 1` |
| 0x04 | 4 | `n_blocks` | `filter_blocks` |
| 0x08 | 4 | `first_block` | `q × 126 × P` |
| 0x0C | 2 | slots | `min(126 × P, n_blocks − first_block)` |
| 0x0E | 18 | reserved | 0 |
| 0x20 | slots × `32 / P` | parts | For plane `p`: words `p × 8 / P` to `(p + 1) × 8 / P − 1` of each block |
| … | to 0xFE8 | | 0 |

Page `q` of plane `p` is `filter_first + p × filter_pages_per_plane + q`.

With `h = key_hash(K)`, the block is `((h >> 32) × n_blocks) >> 32`. In word `i`, the bit is `((h mod 2^32) × SALT[i] mod 2^32) >> 27`. If any of the 8 bits is 0, the table has no entry for the key. The filter says nothing about range tombstones.

`SALT` = `47b6137b 44974d91 8824ad5b a2b7289d 705495c7 2df1424b 9efc4947 5c6bfb31` (hexadecimal `u32`).

### 5.9 Range tombstones

Type 9, `rd_pages` pages after the filter:

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0x00 | 4 | used | 4,064 on every page but the last; 1 to 4,064 there |
| 0x04 | 4 | reserved | 0 |
| 0x08 | used | | The next bytes of the stream |
| … | to 0xFE8 | | 0 |

The stream is `rd_fragments` records. A record may cross pages:

varint start length, varint end length, varint count, start, end, count × `u64` sequence numbers.

- A fragment covers `[start, end)`. End length 0 means no upper bound, and only the last fragment may have it. Otherwise `start < end`. Both are at most 1,024 bytes.
- Fragments are in key order and do not overlap. Two that touch have different sequence lists.
- The count is at least 1. The sequence numbers strictly descend and are within 1 to `MAX_SEQ`. The largest and smallest in the section are `rd_max_seq` and `rd_min_seq`.
- The stream ends exactly after the last record, and the totals equal the footer's `rd_fragments`, `rd_seqs` and `rd_key_bytes`.
- Footer bounds, with `cap = rd_pages × 4,064`: `rd_pages ≥ 1`, `1 ≤ rd_fragments ≤ rd_seqs`, `11 × rd_fragments ≤ cap`, `rd_key_bytes + 8 × rd_seqs + 3 × rd_fragments ≤ cap`.

**Meaning.** A fragment with sequence number `r` hides every version of a key in its range with a sequence number **below** `r`, from readers at `r` or above.

### 5.10 Get map

Type 10, only in interleaved tables. It tells a reader which pages a value may need before it has read the key page. It is redundant: a reader may ignore it.

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0x00 | 4 | used | 1 to 4,064 |
| 0x04 | 4 | reserved | 0 |
| 0x08 | used | | Whole records |
| … | to 0xFE8 | | 0 |

There is one record per key page, in order. A record never crosses pages, and goes in the first page with room after the one before it.

| First byte | Rest | Meaning |
|---|---|---|
| 0x00 | — | No `HAS_RUN` |
| 0xFF | — | More than 254 distinct tags: not listed |
| `m` = 1 to 254 | `u8` `d`, then `m` × {`u8` tag, `u8` `x`} | One pair per distinct tag among the entries of kinds 4 and 5, in order of first appearance |

- `d` is `p − base`, or 0 if `head` is 0. At most 16.
- `x` bit 7: a value with this tag starts in page `base`, and `head` is not 0.
- `x` bits 0–6: the last of the key page's own value pages on which a value with this tag ends, as an offset from the key page. 0 means none; bit 7 is then set.
- The first pair has bit 7 set if `d ≥ 1`. No pair has it if `d` is 0. The largest offset is the key page's `run_pages`.

### 5.11 Dictionaries

Slot `s` (1 to `dict_count`) is entry `s − 1` of the footer's directory at 0x900:

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0 | 8 | `dict_id` | `H(the dictionary's bytes, SEED_FILE)`. No two are equal |
| 8 | 4 | first page | Relative to `dict_first` |
| 12 | 4 | length | 1 to 65,535 |

Each dictionary is its raw bytes, padded with zeros to whole pages, with no trailer. They fill the region in directory order. Only packed values use them ([section 6](#6-packed-values)).

## 6. Packed values

A value of kind 2 or 5 is a canonical varint `raw_len`, then exactly one `simdlz` block. `raw_len` is 2 to 65,536 and above the stored length (varint and block together). The block unpacks to exactly `raw_len` bytes, with the page's dictionary if it has one.

The block does not store its own length. It is `total` bytes: the stored length less the varint. It has no magic, version or checksum either. The checks below do not find all damage, and a damaged block can unpack to wrong bytes without an error, so **check the page's checksum or `rhash` before unpacking**.

A block is a list of **ops**. An op copies some **literals** (bytes stored in the block), then a **match** (bytes that came earlier, at an **offset** back). Either can be missing. An op is described by a **token** of one byte.

| Section, in order | Size | Content |
|---|---|---|
| header | 2 | The number of ops `n_ops`, and for short blocks a flag. A `u16` |
| literals | `n_lit` | What the other sections leave |
| offsets | below | The last one first |
| tokens | `n_ops` | The first one first. They end the block |

**Header.** If `raw_len` is at most 4,096, bits 0 to 14 are `n_ops`, and bit 15 says that the block is **narrow**. Otherwise all 16 bits are `n_ops`, and the block is **wide**. `n_ops` is at least 1: 0 is reserved for other kinds of blocks. A narrow block never uses a dictionary. A reader that has one unpacks the block as if there were none.

`simdlz` also defines a raw block, whose `total` is `raw_len`. A packed value never has one, because its stored length would not be below `raw_len`.

**Tokens 0 to 237** have a match. Within a row, the tokens count up with the match length. "New" means that the op takes the next offset of the block, "last" that it uses the offset of the match before it.

| Tokens | Offset | Literals | Match length |
|---|---|---|---|
| 0 to 27 | new | 0 | 5 to 32 |
| 28 to 45 | new | 1 | 5 to 19, 30 to 32 |
| 46 to 61 | new | 2 | 5 to 18, 30, 32 |
| 62 to 82 | new | 3 | 5 to 20, 22, 28, 30 to 32 |
| 83 to 100 | new | 4 | 5 to 16, 18, 19, 21, 30 to 32 |
| 101 to 118 | new | 5 | 5 to 18, 20, 25, 29, 32 |
| 119 to 134 | new | 6 | 5 to 17, 19, 25, 28 |
| 135 to 145 | new | 7 | 5 to 14, 16 |
| 146 to 156 | new | 8 | 5 to 15 |
| 157 to 163 | new | 9 | 5 to 11 |
| 164 to 170 | new | 10 | 5 to 11 |
| 171 to 176 | new | 11 | 5 to 10 |
| 177 to 182 | new | 12 | 5 to 10 |
| 183 to 187 | new | 13 | 5 to 9 |
| 188 to 193 | new | 14 | 5 to 10 |
| 194 to 198 | new | 15 | 5 to 9 |
| 199 to 230 | last | 0 | 1 to 32 |
| 231 to 235 | last | 1 | 5 to 7, 15, 32 |
| 236 | last | 2 | 6 |
| 237 | last | 9 | 7 |

For example, token 28 is a new offset, 1 literal and a match of 5 bytes, and token 43 is the same with a match of 30 bytes. To check a copy of the table, write tokens 0 to 237 in order as three bytes each: 0 for new or 1 for last, the literals, the match length. The XXH3-64 (seed 0) of these 714 bytes is `0x68226743475187B0`.

**Tokens 238 to 255** have no match: 238 is 32 literals, 239 is 48, and `t` from 240 is `t − 239` literals.

**Offsets.** Let `n_off` be the number of tokens that take a new offset. The offsets are stored from the end to the start: the first one that the ops take is right before the tokens.

- **Wide:** offset `i` (from 0) is the `u16` that starts `2 × (i + 1)` bytes before the tokens.
- **Narrow:** two offsets take 3 bytes, a little-endian integer of 24 bits. The first of the two is its high 12 bits, the second its low 12 bits. The first pair is in the 3 bytes right before the tokens, the next pair in the 3 bytes before those. If `n_off` is odd, the last offset is the high 12 bits of a `u16` right after the literals. A writer sets the low 4 bits to 0, and a reader ignores them.

So the offsets take `2 × n_off` bytes, or `ceil(1.5 × n_off)` in a narrow block, and `n_lit` is what is left.

**To unpack,** start with no output and no last offset. For each token in order:

1. Copy the op's literals, the next ones of the literal section, to the output.
2. If the op takes a new offset, read it. It becomes the last offset.
3. If the op has a match, copy that many bytes from the last offset back to the output. The dictionary lies directly before the output.

After the last token, copy the literals that are left. There may be none.

**Rules.** A block that breaks one is `Corruption`:

- `total` is at least 3, and `n_ops` at least 1;
- the tokens and the offsets fit behind the header;
- the first op with a match takes a new offset;
- an offset, new or last, is at least the match length of the op that uses it, so a match never overlaps the bytes it writes;
- an offset does not pass the start of the dictionary, or of the output if there is none;
- the ops use at most `n_lit` literals;
- `n_lit` and all match lengths add up to `raw_len`.

**Example.** This narrow block of 25 bytes unpacks to the 40 bytes `abcdefghabcdefghabcdefgh123abcde-123abc!`:

```text
05 80 61 62 63 64 65 66 67 68 31 32 33 2D 21 90 00 13 80 00 95 CE F2 00 1D
```

The header `0x8005` is narrow with 5 ops, so the last 5 bytes are the tokens. Three of them (`95`, `00`, `1D`) take a new offset, which makes 5 bytes of offsets: `13 80 00` holds 8 and 19, and `90 00` holds 9. The 13 bytes in between are the literals `abcdefgh123-!`.

| Token | Literals | Match | Offset | Output |
|---|---|---|---|---|
| `95` | 8 | 8 | 8, new | `abcdefgh` `abcdefgh` |
| `CE` | 0 | 8 | 8, last | `abcdefgh` |
| `F2` | 3 | none | | `123` |
| `00` | 0 | 5 | 19, new | `abcde` |
| `1D` | 1 | 6 | 9, new | `-` `123abc` |

The literal that is left, `!`, ends the output.

## 7. What is frozen, and compatibility

### 7.1 Frozen for all of 1.x

These never change in any 1.x release, whatever the version field says. An older build can therefore always tell a newer file from a damaged one.

| Format | Magic | Version | Features | Checksum |
|---|---|---|---|---|
| `CURRENT` | — | The form of the lines before the last | — | The last line is 16 lowercase hexadecimal digits and `\n`: `H(everything before it, SEED_FILE)`. The text before it ends in `\n` |
| Manifest header | 0x00, 8 bytes | 0x08, `u32` | 0x0C required, 0x20 optional, `u32` each | 0x38: `H(0x00..0x38, SEED_FILE)` |
| Manifest record | — | Type at 0x04, `u8` | Edit tags | The 32-byte frame of [3.3](#33-manifest-record): `len`, `hcheck` and `pcheck`, seeded by the header's nonce at 0x18 |
| Segment header | 0x00, 8 bytes | 0x08, `u32` | 0x0C flags, `u32` | 0x38: `H(0x00..0x38, SEED_WAL)`, without the store key |
| Log record | — | 0x04, `u8` | 0x05 kind, 0x06 flags; operation and keyspace in the body | The 32-byte frame of [4.2](#42-record), with `body_len` at 0x00, `head_check` at 0x14 and the checksum at 0x18, their seeds with the segment number and the store key, and the link rule |
| Table footer | 0x00, 8 bytes | 0x08, `u32` | 0x0C flags, 0xF1 `codec_mask`, 0xFF5 codec | The page trailer, and the identity at 0x10 to 0x34 that seeds it |
| Table page with a trailer | — | 0x00 layout (key and index pages) | 0x02 flags and 0xFF5 codec (key and index pages) | The trailer of [5.1](#51-page-trailer-and-object-seed), its page types, and the object seed |

The fields of the segment header from 0x10 to 0x38, `store_key` among them, are defined by version 2 with flags 0. A later version may change them, so a reader checks the version and flags before it looks at the key.

Also frozen:

- the start of a log record's body: the `u32` operation count, and for each operation its `u8` operation and varint keyspace. `body_len` may be any `u32` in a later version;
- the 4,096-byte page, and the footer as the last page;
- the hash seeds of [section 1](#1-conventions), and the store key: the first 8 bytes of `store_uuid`;
- the file names `CURRENT`, `MANIFEST-{n}`, `{n}.gtb`, `wal/{n}.log`, `LOCK` and `lost/`;
- the meaning of every value defined in this file. A value is never reused for something else.

### 7.2 Newer, older or damaged

A reader first checks that the bytes are **authentic**: the magic and every checksum over the field verify. For the log record where reading stops, that is `head_check`, checksum and link. For a record found after it, or in a segment that is not usable, the link cannot be checked and is not needed. Bytes inside a verified record's body are never judged as a record.

- **Not authentic:** `Corruption`, or a torn tail where sections 3.4 and 4.4 allow one.
- **Authentic, with an unknown value in a field listed in the table below:** `UnsupportedVersion`, with the path, what was found and what the build supports. It is never a torn tail and never garbage.
- **The same for the pre-release formats:** manifest version 1, footer version 2, codec 1 and `codec_mask` bit 1. The error's text says that an older build wrote it.
- **Any other broken rule:** `Corruption`. That includes a known value in the wrong place, and an undefined value in a field not listed.

`UnsupportedVersion` covers:

| Format | Unknown value |
|---|---|
| `CURRENT` | The form of the lines before the last |
| Manifest | Version, a required feature bit, record type, edit tag. An unknown **optional** feature bit is not an error: the reader goes on ([7.4](#74-adding-a-feature)) |
| Log segment | Version, flags. Whatever the store key, and also in a segment below the log floor. Version 1 is the exception ([4.1](#41-segment-header)) |
| Log record | Version, kind, flags, operation, a keyspace other than 0. Only in a record that verifies with this store's key |
| Table | Footer version, flags and `codec_mask` bits; key and index page layout and flags; a trailer codec other than 0 and 4 on a footer, key or index page |

- **Open** fails and changes nothing on disk. It does not read key pages, so a newer key page is found by the get, scan, compaction, verify or repair that reads it.
- **A compaction** that meets one returns the error. The store is not poisoned and the table is not marked as damaged.
- **Verify** reports it as its own kind of problem, not as damage.
- **Repair**, also with `--rebuild-manifest`, checks everything first, and refuses before it changes anything.
- **A newer table that the manifest does not list** is moved to `lost/`, like any other.

### 7.3 The promise

- **Every 1.x release reads every store written by any 1.x release.**
- **Downgrade:** an older 1.x release opens a store until the store uses a feature with a **required** bit that release does not know. It then refuses with `UnsupportedVersion` and changes nothing. It ignores a feature with an optional bit.
- **By default, the reader for a new feature ships at least one release before its writer is switched on.** The release just before the switch can then still open the store.

### 7.4 Adding a feature

1. Give it an unused manifest feature bit. If it changes the bytes of a format in this file, also give it an unknown value in a field that the table in [7.2](#72-newer-older-or-damaged) lists for that format.
   - Nothing else is recognised as newer. A new value kind, page type, `bound_flags` value or use of a reserved field needs a listed value beside it: a new footer flag, footer version, page flag, codec or edit tag.
   - Filter, range-tombstone, get-map and dictionary pages, value pages and `simdlz` blocks have no listed field. A change to one of them needs a new footer flag, footer version or codec.
2. Use a **required** bit if a reader that does not know the feature would read the store wrongly or refuse its bytes, or if those bytes must survive a downgrade. Use an **optional** bit only if the store stays correct when an older build ignores the feature, writes to the store and drops the bit.
3. Ship the reader. Ship the writer in a later release, off or on.
4. The writer first makes the feature bit durable, by switching to a new manifest that has it. Only then does it write the first byte that uses the feature. Every later manifest carries all bits in use that the build knows.
5. Opening a store never starts the use of a feature, so it never adds a bit.

**What an optional bit promises.** An older build may ignore it, and still reads and writes everything else correctly. It does **not** promise that the bit or the feature's extra data survives. A build writes only the optional bits it knows, and every open for writing starts a new manifest, so an older build drops the bit. To a newer build, a missing bit therefore means that an older one may have written since, and that the feature's extra data may be stale. It must discard or rebuild that data before it sets the bit again.

For example, suppose release 1.5 keeps key statistics in a file of its own, under a name this document does not define, and marks that with an optional bit. Release 1.4 opens the store, ignores the file, adds keys, and writes a manifest without the bit. Every key is still right, but the statistics are not. Back on 1.5, the file is still there and the bit is not, so 1.5 throws the file away and counts again. A new kind of value in the tables could not work this way: 1.4 would have to read it, so it needs a required bit.

## 8. Parameters

**Stored in each table.** A reader takes these from the table and needs no setting. Tables written with different settings live in one store.

| Parameter | Where |
|---|---|
| Inline limits `C` and `O` | Footer 0xC0, 0xC2 |
| Runs or interleaved | Footer flag bit 1 |
| Filter blocks, planes, bits per key | Footer 0x54 to 0x61 |
| Codec and dictionaries | Footer 0xE8 to 0xF2 and 0x900; the key page's trailer and `aux` |
| Range tombstones | Footer flag bit 0 and 0xC4 to 0xE8 |
| `vend` column or not | Key page flag bit 8 |
| How far back a value starts | Each interleaved key page's `base` |
| The options a compaction wrote it with, as a hash | Footer flag bits 2 and 3 and 0x980 |
| Identity | Footer 0x10 to 0x34, and the manifest |

**Only the writer decides.** They change which valid bytes are written. A reader must not assume them.

- When a key page, table, segment or manifest is full: `table_bytes`, `wal_segment_bytes`, `max_manifest_bytes`, `memtable_bytes`, `memtable_range_del_bytes`, `table_range_del_bytes` and the page-filling rules.
- The largest batch a write accepts: `max_batch_bytes`, up to the limit of [section 1](#1-conventions).
- `max_back`, up to the fixed bound of 16.
- Which values are packed: `compression.codec`, `bottommost_codec`, `min_value_bytes`, and the rule that packing must save one eighth.
- Whether to train a dictionary, and how. The current writer stores at most one per table.
- Filter size. The current writer uses 11 bits per key and one plane.
- `lean_pages`: whether to use sequence number 0 and `NO_VEND`.
- Which tables to compact, and when, and the size of each level.
- `RESERVE`'s size.

[COMPRESSION.md](COMPRESSION.md) explains the settings that concern compression and page layout.

**Fixed by the format version:** the page size, the block format of [section 6](#6-packed-values), the limits of [section 1](#1-conventions), 256 entries per key page, 64 value pages per key page, the back bound of 16, the bound of 2,048 on `C`, the 65,536-byte large-value threshold and segment, 509 directory entries per page, 8 dictionaries, 128 dictionary pages, 32 levels, the seeds, `SALT` and all hash rules.

## 9. Why replay is correct

This covers one store on one node, opened with a readable manifest. It does not cover replication, or a repair that rebuilds a lost manifest ([9.6](#96-what-this-does-not-cover)). Names in parentheses are functions in `crates/gluon-storage/src`.

**Claim.** After a crash, opening the store gives every key the same answer as applying the log's operations, from the first ever written to the last good record, in order. A crash during the open and another open change nothing.

### 9.1 One operation, one sequence number

Operation `i` of a record with `seq` = `s` has sequence number `s + i`. The writer (`Core::write` in `db.rs`) and the reader (`Replay::event` in `db.rs`) both compute it that way, and it is not stored anywhere else. `parse_record` in `wal.rs` requires each record to start where the last one ended, and the chain requires the same across segments. So a sequence number names one operation, and replay gives each operation the number it had. The record checksums are seeded with the store key and the segment number, and the link ties each record to the one before, so replay takes no record from another store or another segment.

### 9.2 The answer depends on a set, not on an order

A read at `S` takes, for its key, the version with the highest sequence number `p ≤ S`, and the highest `r ≤ S` of the range deletes that cover the key. The value is visible if the version is not a tombstone and `r < p` (`decide` in `db.rs`). `r` and `p` are never the same operation, so they never tie. The answer therefore depends only on the set of (sequence number, operation) pairs, and adding a pair that is already there changes nothing. **Applying a record twice is applying it once.**

Reads stop at the first source with an answer, newest first. That is right as long as every newer source holds only higher sequence numbers for the key than the older ones. 9.3 shows it for the log against the tables.

### 9.3 Tables and log do not overlap

- When a memtable is sealed, the log moves to a new segment `R` first (`Core::seal`). Every operation in the memtable is in a segment below `R`, and every later one is in `R` or above.
- The flush syncs the table and its directory entry. Then **one** synced edit adds the table, sets `LogNumber` to `R` and raises `LastSeq` (`Core::flush_body`). Memtables are flushed oldest first. Segments below `R` are deleted only after that.
- So the manifest is always in one of two states: the table is not listed and its segments are above the floor, or the table is listed and they are below it. Every operation in the log from the floor up has a higher sequence number than every operation that went into a listed table.
- A flush that crashed before its edit leaves a `build-` file, which open deletes, or, if it crashed after the rename, a table no manifest lists, which open moves to `lost/`. Either way open replays its segments.
- Recovery follows the same rule (`Db::recover`). It replays into empty memtables and may write tables, but only the new manifest lists them, together with the new floor. Until `CURRENT` names that manifest, the old manifest and tables are in place, and so is every good record of the log. Recovery may already have cut the tail to its good records and added an empty segment that links to it. The next open reads the same operations.
- A segment below the floor that a crash left behind is never replayed. Open reads it only to look for a newer version, damage or another store's key, then clears it as [4.4](#44-reading-the-log) says.

Replay thus always starts from the floor and always runs over the whole rest of the log. It never adds an old operation without the newer ones that hide it.

### 9.4 The rewrite to sequence 0

With `lean_pages`, a compaction writes sequence number 0 in place of `p` for a version (`merge` in `compaction.rs`) only when all of these hold:

- no level below the output holds a table;
- `p ≤ oldest`, the lowest sequence number any reader can use, now or later (`Core::compaction_oldest`);
- the version is not a tombstone.

It keeps only one such version per key, the newest at or below `oldest` (`DropRule`). The rewrite changes no answer:

- **Against other versions.** Older versions of the key were inputs, and are dropped. Newer ones are above `p`, hence above 0.
- **Against range deletes.** One that covers the key and is newer than `p` hides the version either way. One older than `p` must not hide it, and none can be left. In a newer source there is none, because newer sources hold only newer operations for the key. In the output itself there is none, because at the lowest level every range delete at or below `oldest` is dropped before the first output is written (a debug assertion in `merge` checks it).
- **Against replay.** By 9.3, every replayed operation is newer than `p`, and its sequence number is at least 1. It wins over 0 exactly as it wins over `p`.
- **Against the checks at open.** The footer's and manifest's `max_seq` stay an upper bound on the original numbers ([5.2](#52-footer)), so `LastSeq` and the log are never compared with a rewritten 0.

### 9.5 Dropping what a range delete covers

A compaction (`GcCursor`, `Beneath` in `range_del/gc.rs`):

- drops a version `p` if one of its inputs has a range delete `r` over the key with `p < r ≤ oldest`. Every reader reads at `r` or above, so none can see the version;
- drops the range delete `r ≤ oldest` itself only if no table below the output level meets its range. Everything older that it could hide was then in the inputs, and has just been dropped. Point tombstones are dropped by the same rule, if no level below holds a table.

A flush (`Core::build_l0`) drops only what something newer in the same memtable hides from every reader. It keeps every key's newest version, tombstones included.

A version already rewritten to 0 is compared as 0. By 9.4, any range delete that later meets it is newer than its original number, so the result is the same.

Can replay bring back something a dropped delete was hiding? That needs an operation older than the delete, in the log at or above the floor. The delete came from a listed table, so by 9.3 everything at or above the floor is newer than it. Such an operation does not exist.

The same argument covers a crash around the compaction. One synced edit removes the inputs and adds the outputs (`Core::compaction_body`), and the input files are deleted only after it. Before the edit the store has the inputs, with the delete and all it hides; after it, the outputs, with neither. Input files still on disk are named by the manifest as removed, and no open reads them as data.

### 9.6 What this does not cover

- **A lost manifest.** `gluon-fsck --repair` can rebuild a manifest from the table footers. A footer does not say that its table has been replaced. If a crash also left some input files of a finished compaction on disk, the rebuilt store reads them too. The engine deletes a compaction's inputs oldest data first, the deepest level and then L0's tables one by one, and syncs the directory in between (`Core::delete_tables`), so the ones left still hold what hides their old values. One case remains: inputs that an open iterator held are deleted later, after those of newer compactions, and a crash in between can bring deleted or overwritten values back. The repair report says so (`leftover_risk`).
- **Unsynced writes.** Writes without `sync_writes` that a power loss removes were never in the log. Their sequence numbers are used again. No table holds them, since a segment is synced before the memtable it covers is flushed.
- **Replication.** Applying a log to another store needs its own argument.
