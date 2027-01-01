# The Gluon store format

This document specifies every byte that Gluon writes to disk. A correct reader can be written from it alone.

Gluon has not made a release yet, and the format can still change. The promise in [section 7](#7-what-is-frozen-and-compatibility) starts with version 1.0.0.

A store is a directory. New writes go to the [write-ahead log](#4-the-write-ahead-log) and to an in-memory table. When that fills up, it is written out as an immutable [table](#5-tables), and later merged with others. The [manifest](#3-current-and-the-manifest) lists the live tables and says where the log starts.

1. [Conventions](#1-conventions)
2. [The store directory](#2-the-store-directory)
3. [`CURRENT` and the manifest](#3-current-and-the-manifest)
4. [The write-ahead log](#4-the-write-ahead-log)
5. [Tables](#5-tables)
6. [Packed blocks](#6-packed-blocks)
7. [What is frozen, and compatibility](#7-what-is-frozen-and-compatibility)
8. [Parameters](#8-parameters)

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
| `SEED_TABLE` | `GLNTABLE` | Key hashes (filter, end values) |
| `SEED_WAL` | `GLN-WAL-` | Log segment header checksum; with the segment number and the store key, log record checksums ([4.2](#42-record)) |
| `SEED_WAL_HEAD` | `GLN-WALH` | With the segment number and the store key, log record `head_check` |
| `SEED_FILE` | `GLNFILE-` | `CURRENT`, manifest header, object seed, dictionaries |

**Limits.**

| | |
|---|---|
| Key | 0 to 1,024 bytes |
| Value | 0 to 67,108,864 bytes (64 MiB) |
| Sequence number | 1 to `MAX_SEQ` = 2^56 − 1. 0 is never given to a write; it appears only in tables ([5.9](#59-reading-a-key)) |
| Batch body | 268,435,456 bytes (256 MiB) and 1,048,576 operations |

**Order.** Keys compare as unsigned byte strings. **Internal order** is key ascending, then sequence number descending.

**Key derivatives.** For a key `K`:

- `key_hash(K) = H(K, SEED_TABLE)`.
- `head(R)`, for the part `R` of a key after a prefix: the first 4 bytes of `R`, zero padded at the end, read as a **big-endian** `u32`, XOR `0x80000000`; the result is stored little-endian. The pad value for an unused head is `0x7FFFFFFF` (bytes `FF FF FF 7F`).

## 2. The store directory

A name with a number has exactly 16 lowercase hexadecimal digits, written `{n}` below. Tables, segments and manifests draw their numbers from one counter, so no two share a number. The counter is `NextFile` in the manifest. It may be behind: a writer starts above it and above every number present in the directory, `wal/` and the tables of `lost/`.

**The number limit.** A file number is at least 1, or 0 where this document says "none", and below `NUMBER_LIMIT` = 2^63 − 1.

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

[Section 5.10](#510-opening-and-repair) has the rules for these files when a store is opened or repaired.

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
| 4 | — | Reserved. Never written; refused as an unknown tag |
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

Read records from offset 64. At offset `pos`, a record header is **authentic** if 32 bytes remain and `hcheck` verifies.

1. **Authentic:** first check the type (unknown: `UnsupportedVersion`), the reserved bytes and the index (`Corruption`), whatever the payload looks like.
2. **Then the payload:** if it is whole and `pcheck` is right, apply the edit. An unknown tag is `UnsupportedVersion`, and any broken rule is `Corruption`. Otherwise the record is a torn tail if it reaches the end of the file (`pos + 32 + len ≥ file length`), else `Corruption`.
3. **Not authentic:** `Corruption` if an authentic record header with an index above the expected one starts at any later byte offset, otherwise a torn tail.

Before returning `Corruption` for a record, look through the rest of the file, from that record on, for an authentic record header with an unknown type, or one with a right `pcheck` and an unknown tag. If there is one, refuse with `UnsupportedVersion` ([7.2](#72-newer-older-or-damaged)). The search may miss a record that lies inside the extents claimed by two damaged records before it.

At a torn tail the state is that of the records before it. If record 0 is not valid, the manifest is `Corruption`. Damage at the end of the file that leaves no later authentic record header cannot be told from a torn tail.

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

**The number limit.** A header that verifies with the store's key and has a `prev` at or above `NUMBER_LIMIT` is `Corruption` wherever the segment is, on the chain or off it, with or without `paranoid_checks`, the option that makes an open fail on a damaged log ([4.4](#44-reading-the-log)). If the segment holds a record of a newer version, it is `UnsupportedVersion`. A `number` at or above the limit is never the one in the file name, so it makes the segment unusable like any other wrong number ([4.4](#44-reading-the-log)).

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

The floor `F` is the manifest's `LogNumber`. The store key comes from the manifest's `store_uuid`, and every record is judged with it. A segment is **usable** if its header keeps every rule of [4.1](#41-segment-header) and it holds that key. A store with no `CURRENT` has no log to read: see [section 5.10](#510-opening-and-repair).

1. **Find the tail:** the highest-numbered usable segment, at or above `F`.
2. **Walk back** along `prev` until segment `F`. (If `F` is 0, until `prev` is 0.) Each `prev` must be lower than the segment that names it, at or above `F`, present and usable. Otherwise the store is `Corruption`, also when the segment is another store's. Do not follow the `prev` of segment `F`. The segments found are the **chain**.
3. **Read forward** from the oldest. Every segment but the tail must hold good records from offset 64 to exactly the `prev_end` in the next segment's header, and the next segment's `first_seq` must be the next sequence number. Otherwise the store is `Corruption`.
4. **In the tail**, read good records up to the first bad one or the end of the file. What follows is not part of the log.
5. **Compare with the manifest.** The log must reach `LastSeq`: the last sequence number before the end of the log (the tail's `first_seq` − 1 if the tail has no record) is not below it. If `F` is not 0, segment `F` must exist and be usable; otherwise the store is `Corruption`, with or without `paranoid_checks`. If `F` is 0 and there is no usable segment, some listed table must hold `LastSeq`, unless it is 0. Otherwise the store is `Corruption`.

**Newer versions.** A segment header with a right magic and checksum and an unknown version or flag is `UnsupportedVersion` whatever its key, on the chain or off it. For records: where steps 3 and 4 stop at a bad record, first look at that record and through what follows it (in step 3, up to `prev_end`) for an authentic record with an unknown value ([7.2](#72-newer-older-or-damaged)). If the bad record's header verifies, what follows starts at the end it gives, otherwise at the next byte. If there is such a record, refuse with `UnsupportedVersion`. Do the same in every segment off the chain, also below `F`. A newer record of another store does not verify with this store's key, so it is not found and refuses nothing. The search may miss a record that lies inside the extents claimed by two damaged records before it, and it does not look inside the extent claimed by a bad record whose header verifies.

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
| Frames ([5.3](#53-frames)) | `frame_pages` | No |
| Dictionaries | `dict_pages` | No |
| Filter | `filter_planes × filter_pages_per_plane` | Yes |
| Range tombstones | `rd_pages` | Yes |
| Note | `note_pages` | Yes |
| Index | `index_pages` | Yes |
| Footer | 1 | Yes |

The frames, the note and the index give the position of every value. A frame and an end value have checksums of their own ([5.3](#53-frames)); the pages with a trailer have theirs there.

### 5.1 Page trailer and object seed

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0xFE8 | 8 | `object_id` | The table's file number |
| 0xFF0 | 4 | `page_no` | The page's number in the file |
| 0xFF4 | 1 | page type | Below |
| 0xFF5 | 1 | codec | 0 |
| 0xFF6 | 2 | reserved | 0 |
| 0xFF8 | 8 | checksum | `H(bytes 0x000..0xFF8, object seed)` |

The payload is `[0, 0xFE8)`, 4,072 bytes. Page types: 2 index, 3 filter, 6 footer, 9 range tombstones, 10 note. Types 1, 4 and 5 and all codecs but 0 are reserved. [Section 7.2](#72-newer-older-or-damaged) says what a reader returns for another codec.

The **object seed** is `H(store_uuid ‖ origin_shard ‖ object_id ‖ nonce, SEED_FILE)` over 36 bytes: 16, `u32`, `u64`, `u64`. A page from another table or store therefore fails its checksum.

### 5.2 Footer

The last page, type 6. Read it first, with the identity and page count from the manifest.

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0x00 | 8 | magic | `GLUONTB3` |
| 0x08 | 4 | version | 8 |
| 0x0C | 4 | flags | Bit 0 `HAS_RANGE_DELS`, bit 2 `FORM`, bit 3 `SETTLED`. Others 0 |
| 0x10 | 8 | `object_id` | These four equal the manifest's |
| 0x18 | 8 | `nonce` | |
| 0x20 | 16 | `store_uuid` | |
| 0x30 | 4 | `origin_shard` | |
| 0x34 | 4 | `frames` | The number of frames. At least 1 |
| 0x38 | 4 | `frame_pages` | `frames + behind_pages` |
| 0x3C | 4 | `behind_pages` | Pages in which no frame starts. 0 if `end_values` is 0 |
| 0x40 | 4 | `note_pages` | 0 exactly when `end_values` is 0 |
| 0x44 | 12 | reserved | 0 |
| 0x50 | 4 | `filter_first` | `frame_pages + dict_pages` |
| 0x54 | 4 | `filter_pages_per_plane` | `ceil(filter_blocks / (126 × filter_planes))` |
| 0x58 | 4 | `filter_blocks` | At least 1 |
| 0x5C | 4 | `filter_millibits_per_key` | What the writer used. Informative |
| 0x60 | 1 | `filter_planes` | 1, 2 or 4 |
| 0x61 | 1 | `filter_hash` | 1 (`key_hash`) |
| 0x62 | 1 | `index_levels` | At least 1 |
| 0x63 | 1 | reserved | 0 |
| 0x64 | 4 | `index_first` | `filter_first + filter_planes × filter_pages_per_plane + rd_pages + note_pages` |
| 0x68 | 4 | `index_pages` | At least `index_levels` |
| 0x6C | 4 | `index_root` | `index_first + index_pages − 1`, and the page before the footer |
| 0x70 | 8 | `entries` | Rows. `frames` to `255 × frames` |
| 0x78 | 8 | `distinct_keys` | 1 to `entries` |
| 0x80 | 8 | `tombstones` | At most `entries`. Point tombstones |
| 0x88 | 8 | `min_seq` | The smallest stored sequence number |
| 0x90 | 8 | `max_seq` | An upper bound on the entries' **original** sequence numbers, before any rewrite to 0. At most `MAX_SEQ`, not below `min_seq` |
| 0x98 | 8 | `raw_key_bytes` | Sum of the entries' key lengths. At most `entries × 1,024` |
| 0xA0 | 8 | `raw_value_bytes` | Sum of the raw lengths of all values |
| 0xA8 | 2 | `smallest_len` | At most 1,024 |
| 0xAA | 2 | `largest_len` | At most 1,024 |
| 0xAC | 2 | `tcp_len` | Length of the common prefix of smallest and largest |
| 0xAE | 2 | reserved | 0 |
| 0xB0 | 8 | `end_values` | At most `frames` |
| 0xB8 | 8 | `end_raw_bytes` | Their raw lengths. `end_values` to `raw_value_bytes`, and 0 without end values |
| 0xC0 | 4 | reserved | 0 |
| 0xC4 | 4 | `rd_pages` | 0xC4 to 0xE8 are 0 without `HAS_RANGE_DELS` ([5.6](#56-range-tombstones)) |
| 0xC8 | 4 | `rd_fragments` | |
| 0xCC | 4 | `rd_seqs` | |
| 0xD0 | 8 | `rd_min_seq` | |
| 0xD8 | 8 | `rd_max_seq` | |
| 0xE0 | 8 | `rd_key_bytes` | Sum of the start and end lengths |
| 0xE8 | 4 | `dict_first` | `frame_pages`, or 0 if `dict_pages` is 0 |
| 0xEC | 4 | `dict_pages` | At most 128 |
| 0xF0 | 1 | `dict_count` | At most 8, and 0 exactly when `dict_pages` is 0 |
| 0xF1 | 1 | `codec_mask` | Bit 5: some key block, value block or piece is packed. Others 0 |
| 0xF2 | 2 | reserved | 0 |
| 0xF4 | 4 | `blocks` | The value blocks of all frames, without the end values. At most `16 × frames` |
| 0xF8 | 8 | `packed_raw_bytes` | Raw bytes of all packed value blocks and pieces. At most `raw_value_bytes`, and 0 if `codec_mask` is 0 |
| 0x100 | 1,024 | smallest | The first entry's key, then zeros |
| 0x500 | 1,024 | largest | The last entry's key, then zeros. Not below smallest |
| 0x900 | 16 × `dict_count` | dictionary directory | [5.8](#58-dictionaries) |
| 0x980 | 8 | `form` | Not 0 exactly when `FORM` is set |
| … | to 0xFE8 | reserved | 0 |

- `FORM`: a compaction wrote the table, and `form` is a hash of the options that shaped its bytes. A reader compares it only with a hash of its own; any other value, like no `FORM`, means that it does not know how the table was written. It decides whether a compaction may move the table to the next level instead of rewriting it, and nothing a read returns.
- `SETTLED`: the table was written with no table below it, and with no reader at a sequence number below its newest. Only with `FORM`, `distinct_keys` equal to `entries`, `tombstones` 0 and no `HAS_RANGE_DELS`. A table in the lowest level need not have it: a compaction may move one there as it is, with its sequence numbers, and `compact_all` rewrites it later.
- With `entries` 0, neither is set.
- If `codec_mask` is 0, `dict_first`, `dict_pages`, `dict_count` and `packed_raw_bytes` are 0.

**A table with only range tombstones** has `entries` = 0. `HAS_RANGE_DELS` is set, `rd_pages` = `index_first` = pages − 1, and the range-tombstone section starts at page 0. All other fields from 0x34 are 0, except the `rd_` fields.

### 5.3 Frames

A frame holds a run of rows: their keys, lengths and sequence numbers in one packed block, and behind it their values in blocks that are packed one by one. So a reader unpacks the keys and then only the values it wants.

**Words.** The *first page* of a frame is the page it starts in, and `E` is where that page ends. A *place* is a byte position in the file. *Raw* means unpacked. A *cut* value is longer than 16,384 bytes. The *end value* of a frame is a value that is cut, or whose block passes `E`. It is always the last row of its frame.

**Where frames start.** The first frame starts at place 0. At most one frame starts in a page. Behind an end value that passes `E`, the next frame may start in the page where the value ends, on 16 bytes. In every other case it starts on a page. A writer uses such a rest of a page if it has at least 1,024 bytes and the first row fits. A frame ends where the next one starts, the last one where the frame region ends.

**Frame header.**

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0 | 8 | checksum | `H(byte 8 of the frame to E, object seed XOR (place of the frame / 16))` |
| 8 | 2 | stored length | Of the key block, and equal to the raw length if it is not packed. The block ends at or before `E` |
| 10 | 2 | raw length | Bits 0–14: 1 to 16,384. Bit 15: the key block is packed |
| 12 | 1 | dictionary slot | Of the value blocks. 0: none |
| 13 | 1 | flags | 0 |
| 14 | 2 | reserved | 0 |

The checksum also covers what is free in the first page, and the start of an end value.

**Key block.** It lies behind the header. If packed, it is one simdlz block ([section 6](#6-packed-blocks)) without a dictionary and without a length in front, shorter than its raw form. Raw, it starts with 20 bytes:

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0 | 1 | `n` | Rows, 1 to 255 |
| 1 | 1 | `W` | The smaller of `R` and 32 |
| 2 | 2 | `p` | Length of the prefix that all keys share |
| 4 | 2 | `R` | Length of the longest *rest*: a key without the prefix. `p + R` is at most 1,024 |
| 6 | 1 | columns | Bit 0: there are key lengths. Bit 1, only with bit 0: of 2 bytes each, else 1. Bit 2: there are kinds. The others are 0 |
| 7 | 1 | `L` | Bytes of a raw length, 0 to 4 |
| 8 | 1 | `S` | Bytes of a sequence number, 0 to 7 |
| 9 | 1 | reserved | 0 |
| 10 | 2 | `T` | Bytes of all key tails |
| 12 | 8 | | The smallest sequence number |

Then follow, without gaps:

| Part | Size | Content |
|---|---|---|
| prefix | `p` | |
| key planes | `W × n` | Byte 0 of every rest, then byte 1 of every rest, and so on. 0 where a rest is shorter |
| key lengths | 0, `n` or `2 × n` | Length of each rest. With 2 bytes: the low byte of every row, then the high byte of every row. Absent if all are `R` |
| key tails | `T` | The bytes of each rest behind its first 32, row after row |
| raw lengths | `L × n` | Of each value: the lowest byte of every row, then the next byte of every row, and so on |
| sequence numbers | `S × n` | Less the smallest one, in the same form |
| kinds | 0 or `n` | Bit 0: a delete. Bit 1: the key equals that of the row before in this frame. Absent if all are 0 |
| stored lengths | `2 × c` | The low bytes, then the high bytes |

- A delete has raw length 0.
- Rows are in order of key, and those of one key from the highest sequence number down. No two rows have both the same.
- `c` is `n`, or `n − 1` if the last value is cut.
- `W`, `L` and `S` are as small as the rows allow.

**Value blocks.** They lie behind the key block, without gaps.

- A block holds the values of consecutive rows of together at most 4,096 raw bytes, or one longer value. Its first row with bytes has the block's stored length. All other rows have 0, also deletes and empty values in front of the first block.
- A frame has at most 16 blocks, without its end value.
- A cut value has pieces of 16,384 raw bytes, the last one shorter. Each piece is a block of its own.
- Blocks and pieces are packed with the dictionary in the frame header, if it names one. A stored length equal to the raw length means not packed; a larger one is `Corruption`. A packed block is one simdlz block without a length in front.
- Only a block with a single value may pass `E`.

**Checksums of an end value.** Go through its pieces from the place of the first one; a value that is not cut has one piece, number 0.

- If a piece ends at or before `E`, the checksum of the frame covers it.
- Else 8 bytes lie in front of it: `H(the stored bytes, piece seed)`. All later pieces have them too. They are not part of the stored length.
- The piece seed is `H(key_hash as u64, sequence number as u64, piece number as u32; object seed)`, 20 bytes.

**List of a cut value.** The last bytes of its frame are the stored lengths of its pieces, `u16` each, and then `H(these lengths, piece seed with the piece number 0xFFFFFFFF)`. Zeros lie between the last piece and the list. No checksum covers these zeros, nor those between a value that is not cut and the next frame. A reader does not use them.

### 5.4 Note

Pages of type 10: `u32` used, `u32` 0, the bytes used, zeros. All but the last have 4,064 used bytes. Their bytes, joined, hold one record for each frame with an end value, in order:

- varint: the number of the frame less that of the record before. The first record counts from −1. So it is never 0;
- `u16`: bits 0–14 are the place of the end value, counted from the start of the first page. Bit 15: the row before it in the frame has the same key;
- `u32`: its raw length;
- `u8`: the dictionary slot of the frame;
- `u16` for each piece: its stored length.

With the note a reader finds an end value, or a part of it, without the first page of its frame. A frame without a record takes one page. A record that differs from its frame is `Corruption`.

### 5.5 Filter pages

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

### 5.6 Range tombstones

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

### 5.7 Index pages

Type 2. A page holds 1 to 256 entries. Each entry stands for one child, a frame or an index page of the level below: its key and sequence number are those of the **last** row under the child. Entries are in internal order.

**Header, 128 bytes:**

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0x00 | 1 | layout | 2 |
| 0x01 | 1 | page kind | 1 |
| 0x02 | 2 | flags | Below |
| 0x04 | 2 | `n` | Entries, 1 to 256 |
| 0x06 | 2 | `cp_len` | Length of the common prefix of the first and last key |
| 0x08 | 1 | `seq_w` | 0, 1, 2, 4 or 8: the smallest that holds `seq_max − seq_base` |
| 0x09 | 1 | index level | The page's level |
| 0x0A | 2 | `seq_off` | Section offsets, below |
| 0x0C | 2 | `vend_off` | |
| 0x0E | 2 | `kheap_off` | |
| 0x10 | 2 | `kheap_len` | At least `cp_len` |
| 0x12 | 2 | `vheap_off` | |
| 0x14 | 2 | `vheap_len` | |
| 0x16 | 2 | reserved | 0 |
| 0x18 | 8 | `seq_base` | The smallest sequence number on the page |
| 0x20 | 8 | `seq_max` | The largest. At most `MAX_SEQ` |
| 0x28 | 4 | `aux` | The number of the first child, below |
| 0x2C | 4 | reserved | 0 |
| 0x30 | 16 | `prefix16` | The first 16 bytes of the common prefix, zero padded |
| 0x40 | 64 | hints | 16 × `u32`: hint `j` is the stored head of the last entry of block `j`; pad heads after the last block |

**Flags.** `CONT_PREV` and `CONT_NEXT` are set exactly when their condition holds.

| Bit | Name | Condition |
|---|---|---|
| 0–1 | | 0. A set one is `Corruption` |
| 2 | `CONT_PREV` | The first key is the last key of the page before in this level |
| 3 | `CONT_NEXT` | The last key is the first key of the next page in this level |
| 4–8 | | 0. A set one is `Corruption` |
| 9–15 | | 0. A set one is `UnsupportedVersion` |

**Blocks.** From 0x80, one block of 128 bytes per 16 entries, `ceil(n / 16)` in all:

| Offset | Size | Lane | Unused lanes |
|---|---|---|---|
| 0x00 | 16 × 4 | `head` of the key after the prefix | Pad head |
| 0x40 | 16 | reserved: 0 | 0 |
| 0x50 | 16 × 2 | `kend`: where the key's bytes in the key heap end | `kheap_len` |
| 0x70 | 16 × 1 | `kinds` | 0 |

The `kinds` byte: bits 0–2 are 0; bits 3–5 are 4 minus the number `v` of key bytes in the head (0 to 4); bit 6 is 0; bit 7 is `SAME_KEY`, set exactly when the key equals that of the entry before. On entry 0 it equals `CONT_PREV`.

**Sections** follow the blocks in this order. Each starts at `align8` of the end of the section before it, so every offset is fixed by the header and a reader refuses any other. An absent section has offset 0 and takes no space. Bytes between sections, and from the last one to 0xFE8, are 0.

| Section | Size | Present | Content |
|---|---|---|---|
| seq | `n × seq_w` | `seq_w` > 0 | `seq − seq_base`, little-endian |
| `vend` | `n × 2` | Always | Where each value ends in the value heap |
| key heap | `kheap_len` | Always | The common prefix, then the key suffixes |
| value heap | `vheap_len` | Always | The values |

The heaps have an offset even when they are empty.

- **Key** `i` is the common prefix, then the first `v` bytes of the head (undoing the XOR and byte order), then `key heap[kend[i−1] .. kend[i]]`, with `kend[−1]` = `cp_len`. The head's other bytes are 0. If `v < 4` the suffix is empty. The last `kend` is `kheap_len`.
- **`vend`** never decreases and starts from 0. The last one is `vheap_len`.

**Level 0** points to frames. `aux` is the page in which the frame of entry 0 starts. It is 0 on the first page. The value of an entry has 5 bytes:

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0 | 2 | pages | From the frame's first page to that of the next frame, or to the end of the region. At least 1 |
| 2 | 1 | start | Where the frame starts in its first page, in units of 16 bytes |
| 3 | 1 | blocks | Value blocks, without the end value. At most 16 |
| 4 | 1 | rows | At least 1 |

**Higher levels** point to index pages. Their values are empty, and child `i` is page `aux + i`. The first page's `aux` is the first page of the level below, and the pages of a level cover the level below in order. The levels are contiguous, level 0 first; the root is the only page of the last level.

Each level is in internal order as a whole. Its first page has no `CONT_PREV`, its last no `CONT_NEXT`, and a page's `CONT_NEXT` equals the next page's `CONT_PREV`. The root's last key is the footer's largest.

To find a key at sequence number `s`, take at each level the first entry not below `(key, s)` in internal order.

### 5.8 Dictionaries

Slot `s` (1 to `dict_count`) is entry `s − 1` of the footer's directory at 0x900:

| Offset | Size | Field | Rule |
|---|---|---|---|
| 0 | 8 | `dict_id` | `H(the dictionary's bytes, SEED_FILE)`. No two are equal |
| 8 | 4 | first page | Relative to `dict_first` |
| 12 | 4 | length | 1 to 65,535 |

Each dictionary is its raw bytes, padded with zeros to whole pages, with no trailer. They fill the region in directory order. Only packed value blocks and pieces use them ([section 6](#6-packed-blocks)).

### 5.9 Reading a key

A store's data are the tables that the manifest lists and the log from its floor up. A read at sequence number `S` takes, for its key:

- the version with the highest sequence number `p ≤ S`;
- the highest `r ≤ S` of the range deletes that cover the key.

The value is visible if the version is not a delete and there is no `r > p`.

**Sequence number 0.** A compaction may write 0 in place of a version's own number. It does so only for a version that is not a delete, that every present and later reader can see, and that has no table of a deeper level below it. No older version of the key and no older range delete over it is left then. So a version with 0 is older than every operation in the log, and than every range delete that covers its key. The footer's and the manifest's `max_seq` still count the original number.

### 5.10 Opening and repair

The files are those of [section 2](#2-the-store-directory).

**The number limit.** In the manifest ([3.3](#33-manifest-record)), `CURRENT` or a segment header ([4.1](#41-segment-header)), a number at or above the limit breaks a rule, after the check for a newer version. A name that holds one, in the store directory, in `wal/` or in `lost/`, is not one of Gluon's: it is "any other name" below. A writer hands out a number only if the next one is below the limit too, since it records that one as `NextFile`. An open for writing takes at least two numbers. If they are not left, it returns `Corruption` before it changes the log, a table, the manifest or `CURRENT`. A read-only open takes none and still works.

- **`lost/`** holds tables the manifest does not list (`{n}.gtb`), damaged segments, segments of another store and long ones with a bad header ([4.4](#44-reading-the-log)) (`{n}.log`), and files that repair replaced (also `MANIFEST-{n}`). If a name is taken, `.1`, `.2` and so on is added. An unlisted table that `lost/` already holds, equal but for its `object_id`, nonce and checksums, is deleted instead. So is a segment, but for a damaged one of this store, that `lost/` already holds byte for byte.
- **`lost/{w}.repair-floor`** is an empty marker that repair writes before it commits, when segment `w`, the new log floor, has a link to the old log that a reader could follow. Only a repair that rebuilds the manifest uses it: it must not replay across the link into segment `w`. A marker is ignored while a live manifest has a log floor below `w`.
- **`build-{n}.gtb`**: a flush, a compaction, a repair and an open whose replay writes tables give each table this name, sync it, and once the last one is written rename them all to `{n}.gtb`, sync the directory and then write the manifest edit (an open or a repair: its new manifest) that lists them. So a killed process leaves a finished table that no manifest lists, which the next open moves to `lost/`, only if it dies between a step's first rename and that edit. A repair killed between its new `CURRENT` and the end leaves the tables it replaced, which the next open moves to `lost/` as well. Any other kill adds no table to `lost/`.
- **Leftovers of a crash**: `build-{n}.gtb`, `CURRENT.tmp`, `RESERVE.tmp`, `LOST.tmp`, `wal/{n}.seal`. A reader ignores them; a writer removes them at open, a `build-{n}.gtb` only after it has switched to its new manifest, so an open that fails on damage leaves it.
- **No `CURRENT`**: the directory is a new store, unless it holds a table or a segment longer than its 64-byte header. Then the store has lost its `CURRENT`: an open returns `Corruption` and deletes nothing, whether or not a record in the segment verifies. A writer appends no record before its first `CURRENT` is durable. A newer segment or manifest is refused with `UnsupportedVersion` before anything is deleted; with no manifest, a segment's records are judged by the key in its own header.
- **No `LOCK`**: an open for writing creates it. A read-only open does not, and returns `InvalidArgument`.
- **A manifest that `CURRENT` does not name**: its content is never used. An open for writing deletes it. With no `CURRENT`, and in repair, it is first read to refuse a newer version with `UnsupportedVersion`; an open with no `CURRENT` leaves one it could not read in place.
- **Any other name** is ignored and left in place.

## 6. Packed blocks

Key blocks, value blocks and the pieces of cut values are packed one by one ([5.3](#53-frames)). Each packed one is exactly one `simdlz` block. Its raw length, `raw_len`, is at most 16,384 and above its stored length, `total`. The block unpacks to exactly `raw_len` bytes, with the dictionary of its frame if it has one. A key block never has one.

The block stores neither length. It has no magic, version or checksum either. The checks below do not find all damage, and a damaged block can unpack to wrong bytes without an error, so **check the checksum that covers it before unpacking**.

A block is a list of **ops**. An op copies some **literals** (bytes stored in the block), then a **match** (bytes that came earlier, at an **offset** back). Either can be missing. An op is described by a **token** of one byte, or of two if its match is long.

| Section, in order | Size | Content |
|---|---|---|
| header | 2 | The bytes of the tokens `n_ops`, and for short blocks a flag. A `u16` |
| literals | `n_lit` | What the other sections leave |
| offsets | below | The last one first |
| tokens | `n_ops` | The first one first. They end the block |

**Header.** If `raw_len` is at most 4,096, bits 0 to 14 are `n_ops`, and bit 15 says that the block is **narrow**. Otherwise all 16 bits are `n_ops`, and the block is **wide**. `n_ops` is at least 1: 0 is reserved for other kinds of blocks. A narrow block never uses a dictionary. A reader that has one unpacks the block as if there were none.

`simdlz` also defines a raw block, whose `total` is `raw_len`. A table never has one: a stored length equal to `raw_len` means that the bytes are not packed.

**Tokens 0 to 234** have a match of up to 32 bytes. Within a row, the tokens count up with the match length. "New" means that the op takes the next offset of the block, "last" that it uses the offset of the match before it.

| Tokens | Offset | Literals | Match length |
|---|---|---|---|
| 0 to 27 | new | 0 | 5 to 32 |
| 28 to 45 | new | 1 | 5 to 19, 30 to 32 |
| 46 to 61 | new | 2 | 5 to 18, 30, 32 |
| 62 to 81 | new | 3 | 5 to 20, 22, 28, 31, 32 |
| 82 to 97 | new | 4 | 5 to 16, 18, 19, 21, 32 |
| 98 to 115 | new | 5 | 5 to 18, 20, 25, 29, 32 |
| 116 to 131 | new | 6 | 5 to 17, 19, 25, 28 |
| 132 to 142 | new | 7 | 5 to 14, 16 |
| 143 to 153 | new | 8 | 5 to 15 |
| 154 to 160 | new | 9 | 5 to 11 |
| 161 to 167 | new | 10 | 5 to 11 |
| 168 to 173 | new | 11 | 5 to 10 |
| 174 to 179 | new | 12 | 5 to 10 |
| 180 to 184 | new | 13 | 5 to 9 |
| 185 to 190 | new | 14 | 5 to 10 |
| 191 to 195 | new | 15 | 5 to 9 |
| 196 to 227 | last | 0 | 1 to 32 |
| 228 to 232 | last | 1 | 5 to 7, 15, 32 |
| 233 | last | 2 | 6 |
| 234 | last | 9 | 7 |

For example, token 28 is a new offset, 1 literal and a match of 5 bytes, and token 43 is the same with a match of 30 bytes. To check a copy of the table, write tokens 0 to 234 in order as three bytes each: 0 for new or 1 for last, the literals, the match length. The XXH3-64 (seed 0) of these 705 bytes is `0x35DCE43498ADCC91`.

**Tokens 235 to 252** have no match: 235 is 32 literals, 236 is 48, and `t` from 237 is `t − 236` literals.

**Tokens 253 to 255** are long. They have no literals, and the byte `b` right behind such a token gives the length of its match. That byte counts in `n_ops`, but it is not a token.

| Token | Offset | Match length |
|---|---|---|
| 253 | new | 33 + `b` |
| 254 | last | 33 + `b` |
| 255 | last | 256 × (1 + `b`) |

**Offsets.** Let `n_off` be the number of tokens that take a new offset. The offsets are stored from the end to the start: the first one that the ops take is right before the tokens.

- **Wide:** offset `i` (from 0) is the `u16` that starts `2 × (i + 1)` bytes before the tokens.
- **Narrow:** two offsets take 3 bytes, a little-endian integer of 24 bits. The first of the two is its high 12 bits, the second its low 12 bits. The first pair is in the 3 bytes right before the tokens, the next pair in the 3 bytes before those. If `n_off` is odd, the last offset is the high 12 bits of a `u16` right after the literals. A writer sets the low 4 bits to 0, and a reader ignores them.

So the offsets take `2 × n_off` bytes, or `ceil(1.5 × n_off)` in a narrow block, and `n_lit` is what is left.

**To unpack,** start with no output and no last offset. For each token in order:

1. Copy the op's literals, the next ones of the literal section, to the output.
2. If the op takes a new offset, read it. It becomes the last offset.
3. If the op has a match, copy that many bytes from the last offset back to the output. The dictionary lies directly before the output. A long match can be longer than its offset: then it repeats the bytes that it has written.

After the last token, copy the literals that are left. There may be none.

**Rules.** A block that breaks one is `Corruption`:

- `total` is at least 3, and `n_ops` at least 1;
- the tokens and the offsets fit behind the header;
- the first op with a match takes a new offset;
- a long token has a byte behind it;
- an offset, new or last, is at least the match length of the op that uses it, or at least 32 for a long match;
- an offset does not pass the start of the dictionary, or of the output if there is none;
- the ops use at most `n_lit` literals;
- `n_lit` and all match lengths add up to `raw_len`.

A writer also ends a match that starts in the dictionary where the dictionary ends. A reader need not find a match that breaks this rule: it may refuse the block, or give any bytes for that match.

**Example.** This narrow block of 25 bytes unpacks to the 40 bytes `abcdefghabcdefghabcdefgh123abcde-123abc!`:

```text
05 80 61 62 63 64 65 66 67 68 31 32 33 2D 21 90 00 13 80 00 92 CB EF 00 1D
```

The header `0x8005` is narrow with 5 ops, so the last 5 bytes are the tokens. Three of them (`92`, `00`, `1D`) take a new offset, which makes 5 bytes of offsets: `13 80 00` holds 8 and 19, and `90 00` holds 9. The 13 bytes in between are the literals `abcdefgh123-!`.

| Token | Literals | Match | Offset | Output |
|---|---|---|---|---|
| `92` | 8 | 8 | 8, new | `abcdefgh` `abcdefgh` |
| `CB` | 0 | 8 | 8, last | `abcdefgh` |
| `EF` | 3 | none | | `123` |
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
| Manifest record | — | Type at 0x04, `u8` | Edit tags | The 32-byte record header of [3.3](#33-manifest-record): `len`, `hcheck` and `pcheck`, seeded by the header's nonce at 0x18 |
| Segment header | 0x00, 8 bytes | 0x08, `u32` | 0x0C flags, `u32` | 0x38: `H(0x00..0x38, SEED_WAL)`, without the store key |
| Log record | — | 0x04, `u8` | 0x05 kind, 0x06 flags; operation and keyspace in the body | The 32-byte record header of [4.2](#42-record), with `body_len` at 0x00, `head_check` at 0x14 and the checksum at 0x18, their seeds with the segment number and the store key, and the link rule |
| Table footer | 0x00, 8 bytes | 0x08, `u32` | 0x0C flags, 0xF1 `codec_mask`, 0xFF5 codec | The page trailer, and the identity at 0x10 to 0x34 that seeds it |
| Table page with a trailer | — | 0x00 layout (index pages) | 0x02 flags and 0xFF5 codec (index pages) | The trailer of [5.1](#51-page-trailer-and-object-seed), its page types, and the object seed |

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
- **Authentic, with another version number,** also a lower one: `UnsupportedVersion` too.
- **Any other broken rule:** `Corruption`. That includes a known value in the wrong place, and an undefined value in a field not listed.

`UnsupportedVersion` covers:

| Format | Unknown value |
|---|---|
| `CURRENT` | The form of the lines before the last |
| Manifest | Version, a required feature bit, record type, edit tag. An unknown **optional** feature bit is not an error: the reader goes on ([7.4](#74-adding-a-feature)) |
| Log segment | Version, flags. Whatever the store key, and also in a segment below the log floor |
| Log record | Version, kind, flags, operation, a keyspace other than 0. Only in a record that verifies with this store's key |
| Table | Footer version, flags and `codec_mask` bits; index page layout, and bits 9 to 15 of its flags; a trailer codec other than 0 and 5 on a footer or index page (5 means simdlz, which these pages never use); the flags of a frame header ([5.3](#53-frames)) |

- **Open** fails and changes nothing on disk. It does not read frames, so a newer frame is found by the get, scan, compaction, verify or repair that reads it.
- **A compaction** that meets one returns the error. The store is not poisoned (a poisoned store refuses writes until it is reopened), and the table is not marked as damaged.
- **Verify** reports it as its own kind of problem, not as damage.
- **Repair**, also with `--rebuild-manifest`, checks everything first, and refuses before it changes anything.
- **A newer table that the manifest does not list** is moved to `lost/`, like any other.

### 7.3 The promise

- **Every 1.x release reads every store written by any 1.x release.**
- **Downgrade:** an older 1.x release opens a store until the store uses a feature with a **required** bit that release does not know. It then refuses with `UnsupportedVersion` and changes nothing. It ignores a feature with an optional bit.
- **By default, the reader for a new feature ships at least one release before its writer is switched on.** The release just before the switch can then still open the store.

### 7.4 Adding a feature

1. Give it an unused manifest feature bit. If it changes the bytes of a format in this file, also give it an unknown value in a field that the table in [7.2](#72-newer-older-or-damaged) lists for that format.
   - Nothing else is recognised as newer. A new row kind, page type, `bound_flags` value or use of a reserved field needs a listed value beside it: a new footer flag, footer version, page or frame flag, codec or edit tag.
   - Filter, range-tombstone, note and dictionary pages, value blocks and `simdlz` blocks have no listed field. A change to one of them needs a new footer flag, footer version or codec.
2. Use a **required** bit if a reader that does not know the feature would read the store wrongly or refuse its bytes, or if those bytes must survive a downgrade. Use an **optional** bit only if the store stays correct when an older build ignores the feature, writes to the store and drops the bit.
3. Ship the reader. Ship the writer in a later release, off or on.
4. The writer first makes the feature bit durable, by switching to a new manifest that has it. Only then does it write the first byte that uses the feature. Every later manifest carries all bits in use that the build knows.
5. Opening a store never starts the use of a feature, so it never adds a bit.

**What an optional bit promises.** An older build may ignore it, and still reads and writes everything else correctly. It does **not** promise that the bit or the feature's extra data survives. A build writes only the optional bits it knows, and every open for writing starts a new manifest, so an older build drops the bit. To a newer build, a missing bit therefore means that an older one may have written since, and that the feature's extra data may be stale. It must discard or rebuild that data before it sets the bit again.

## 8. Parameters

**Stored in each table.** A reader takes these from the table and needs no setting. Tables written with different settings live in one store.

| Parameter | Where |
|---|---|
| Filter blocks, planes, bits per key | Footer 0x54 to 0x61 |
| Codec and dictionaries | Footer 0xE8 to 0xF2 and 0x900; the frame header |
| Range tombstones | Footer flag bit 0 and 0xC4 to 0xE8 |
| The options a compaction wrote it with, as a hash | Footer flag bits 2 and 3 and 0x980 |
| Identity | Footer 0x10 to 0x34, and the manifest |

**Only the writer decides.** They change which valid bytes are written. A reader must not assume them.

- When a frame, table, segment or manifest is full: `table_bytes`, `wal_segment_bytes`, `max_manifest_bytes`, `memtable_bytes`, `memtable_range_del_bytes`, `table_range_del_bytes` and the rules that fill a frame.
- The largest batch a write accepts: `max_batch_bytes`, up to the limit of [section 1](#1-conventions).
- Which blocks are packed: `compression.codec`, `bottommost_codec`, and the rule that packing must save one eighth of a value block, or anything of a key block. Blocks of at most 64 bytes are never packed.
- Whether to train a dictionary, and how, with `compression.min_value_bytes`. The current writer stores at most one per table.
- Filter size. The current writer uses 11 bits per key and one plane.
- `lean_pages`: whether to use sequence number 0.
- Which tables to compact, and when, and the size of each level.
- `RESERVE`'s size.

[COMPRESSION.md](COMPRESSION.md) explains the settings for compression.

**Fixed by the format version:** the page size, the block format of [section 6](#6-packed-blocks), the limits of [section 1](#1-conventions), 255 rows and 16 value blocks per frame, the 4,096 raw bytes that rows share in a block, the pieces of 16,384 raw bytes, 256 entries per index page, 8 dictionaries, 128 dictionary pages, 32 levels, the seeds, `SALT` and all hash rules.
