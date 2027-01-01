# simdlz

[![CI](https://github.com/maxpert/simdlz/actions/workflows/ci.yml/badge.svg)](https://github.com/maxpert/simdlz/actions/workflows/ci.yml)

Fast, SIMD-first compression for small blocks and streams, in Rust.

`simdlz` is for data that is stored in small pieces and read back one piece at a time, such as database pages, cache
entries and messages. Each block holds 1 byte to 1 MiB, or up to 64 KiB with a dictionary, and is decompressed on its
own. In the block benchmarks below, it is on average faster than LZ4, with smaller output.

The format is its own: `simdlz` can't read or write LZ4 or zstd data. If size matters more than speed, use zstd.

- Shared dictionaries for small blocks, with a built-in trainer
- NEON, SSE4.2 and AVX2, selected at run time, with a portable fallback and the same output on every CPU
- Optional frame format (`frame` feature) for data of any size: checksums, streams with little memory, several threads,
  and reads from any position
- No C code

**Status:** beta. The API and the formats can change before 0.1.0, so don't use it for data you need to keep.

## Benchmarks

### Blocks

Geometric mean over 13 files: the 12 of the [Silesia corpus](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia) and
JSON from [GH Archive](https://www.gharchive.org/), in 4 KiB blocks on one core of an Apple M3 Pro:

| Compressor | Ratio | Compression | Decompression |
|---|---:|---:|---:|
| **simdlz** | **1.67** | **1,346 MB/s** | **14,542 MB/s** |
| LZ4 1.10 -1 | 1.62 | 928 MB/s | 5,172 MB/s |
| ZXC 1.1 -3 | 1.49 | 818 MB/s | 12,431 MB/s |
| zstd 1.6 -1 | 2.18 | 398 MB/s | 954 MB/s |

With a 64 KiB dictionary, which is not counted in the ratio:

| Compressor | Ratio | Compression | Decompression |
|---|---:|---:|---:|
| **simdlz** | **2.02** | **1,109 MB/s** | **14,000 MB/s** |
| LZ4 1.10 -1 | 1.94 | 921 MB/s | 5,753 MB/s |
| ZXC 1.1 -3 | 2.01 | 177 MB/s | 8,088 MB/s |
| zstd 1.6 -1 | 2.52 | 399 MB/s | 1,310 MB/s |

Results depend on the data and the CPU. The blocks are read in file order. In random order, `simdlz`
decompresses them at 9,300 MB/s and LZ4 at 4,531 MB/s, without a dictionary.

On the Intel CPU we tested, a laptop from 2012 with SSE4.2, the lead over LZ4 is smaller: 23% in compression and 26% in
decompression without a dictionary, and only 1% in compression with blocks of 256 KiB. LZ4 is faster there on some
files, by up to 26%, and ZXC decompresses faster without a dictionary. With blocks of 256 KiB and more, ZXC also
decompresses faster on the M3 Pro. The speed of the AVX2 code has not been measured.

The rows of ZXC and zstd are from earlier runs. In new ones, both were about 3% faster.

### Streams

1 MiB from each of the same 13 files, joined, on one thread of an Apple M3 Pro. The data goes in and comes out in pieces
of 4 KiB. An asterisk marks the default size of a library:

| Compressor | Block or window | Ratio | Writing | Reading | Writer memory | Reader memory |
|---|---:|---:|---:|---:|---:|---:|
| **simdlz** | **1 MiB\*** | **1.94** | **946 MB/s** | **8,863 MB/s** | **233 KiB** | **193 KiB** |
| **simdlz** | **64 KiB** | **1.88** | **1,010 MB/s** | **9,238 MB/s** | **169 KiB** | **129 KiB** |
| LZ4 1.10 -1, independent | 1 MiB | 1.88 | 901 MB/s | 4,868 MB/s | 1,040 KiB | 2,048 KiB |
| LZ4 1.10 -1, linked | 64 KiB* | 1.88 | 891 MB/s | 4,631 MB/s | 208 KiB | 256 KiB |
| LZ4 1.10 -1, independent | 64 KiB | 1.85 | 799 MB/s | 3,860 MB/s | 80 KiB | 128 KiB |
| ZXC 1.1 -3 | 64 KiB | 1.79 | 441 MB/s | 8,312 MB/s | 614 KiB | 261 KiB |
| zstd 1.6 -1 | 64 KiB | 2.33 | 728 MB/s | 1,640 MB/s | 521 KiB | 350 KiB |
| zstd 1.6 -1 | 512 KiB* | 2.46 | 660 MB/s | 1,704 MB/s | 1,338 KiB | 990 KiB |

JSON from GH Archive, with a 64 KiB dictionary, which is not counted in the ratio or the memory. ZXC's streams take none:

| Compressor | Block or window | Ratio | Writing | Reading | Writer memory | Reader memory |
|---|---:|---:|---:|---:|---:|---:|
| **simdlz** | **64 KiB\*** | **5.90** | **1,786 MB/s** | **12,298 MB/s** | **185 KiB** | **83 KiB** |
| LZ4 1.10 -1, independent | 64 KiB | 5.31 | 1,294 MB/s | 4,411 MB/s | 80 KiB | 128 KiB |
| zstd 1.6 -1 | 64 KiB | 6.41 | 1,178 MB/s | 2,623 MB/s | 489 KiB | 350 KiB |
| zstd 1.6 -1 | 512 KiB* | 9.61 | 1,310 MB/s | 3,096 MB/s | 1,306 KiB | 990 KiB |

- **LZ4 with independent blocks** of 64 KiB needs half the memory of `simdlz` to write, or less. Its output is larger. The
  caller has to bring an output buffer, which is not counted.
- **LZ4 with linked blocks** is the default of its library. On the 13 files, its output is 4% larger than that of `simdlz`
  at its default size. With blocks of 64 KiB in both, it is as small there, and 10% smaller on the JSON without a
  dictionary. Linked blocks can't be decompressed on their own.
- **zstd** compresses smaller, but is slower.
- **Threads:** with 4 threads, `simdlz` writes at 3.6 GB/s, zstd at 2.6 GB/s and ZXC at 1.6 GB/s. With 8 threads, ZXC
  decompresses faster from memory: 56 GB/s against 49 GB/s. The LZ4 library has no threads.
- **On the Intel laptop,** LZ4 writes this stream up to 10% faster than `simdlz`, and ZXC reads it faster: 2.5 GB/s against
  2.1 GB/s.

Checksums were off in all libraries. `simdlz` writes them by default: then it writes at 942 MB/s and reads at 7,925 MB/s.
The rows of zstd and ZXC are from earlier runs. [BENCHMARKS.md](https://github.com/maxpert/simdlz/blob/main/BENCHMARKS.md)
has all results and how they were measured.

## Installation

Requires Rust 1.95 or later. `no_std` and big-endian targets are not supported. CI tests Linux (x86-64, 32-bit x86 and
ARM64) and macOS (ARM64). Windows is not tested. Not on crates.io yet, so add it from Git:

```toml
[dependencies]
simdlz = { git = "https://github.com/maxpert/simdlz" }
# For frames and streams:
# simdlz = { git = "https://github.com/maxpert/simdlz", features = ["frame"] }
```

## Usage

```rust
fn main() -> Result<(), simdlz::Error> {
    let data = b"hello hello hello hello hello hello hello hello hello hello";

    let block = simdlz::block::compress(data)?;
    // A block stores neither its compressed nor its decompressed length: keep both.
    let back = simdlz::block::decompress(&block, data.len())?;

    assert_eq!(back, data);
    Ok(())
}
```

For many blocks, reuse a `Compressor` and a `Decompressor`: they keep their working memory. Larger blocks compress
better, but a block must be decompressed whole. Choose the size you usually read at once.

### Dictionaries

Small blocks compress much better with a dictionary trained on similar data. Store the dictionary: blocks compressed
with it can't be decompressed without it.

```rust
use simdlz::{Compressor, Dict, DictDecompressor};

fn with_dictionary(samples: &[&[u8]], data: &[u8]) -> Result<(), simdlz::Error> {
    // To compress: train on samples that look like your data.
    let encoder_dict = simdlz::train_encoder_dictionary(samples, simdlz::MAX_DICT_SIZE)?;
    let mut block = Vec::new();
    Compressor::new().compress_block_append(data, Some(&encoder_dict), &mut block)?;

    // To decompress: only the dictionary bytes are needed.
    let dict = Dict::new(encoder_dict.as_bytes())?;
    let mut decompressor = DictDecompressor::new(&dict);
    let back = decompressor.decompress_block_ref(&block, data.len())?; // borrowed, no copy
    assert_eq!(back, data);
    Ok(())
}
```

### Frames

A frame holds data of any size and stores the lengths for you. It needs the `frame` feature.

```rust
use simdlz::frame::{self, FrameOptions};

fn main() -> Result<(), simdlz::Error> {
    let data = b"content of any size ".repeat(10_000);
    // `None`: no dictionary.
    let packed = frame::compress(&data, None, &FrameOptions::new())?;
    // The last argument is the most output you accept: larger content is an error.
    let back = frame::decompress(&packed, None, 1 << 20)?;
    assert_eq!(back, data);
    Ok(())
}
```

By default, the blocks in a frame have checksums. They detect accidental damage, but not deliberate changes.
The documentation of `simdlz::frame` lists what they miss.

### Streaming

For data that is larger than memory, or that arrives in pieces:

```rust
use std::fs::File;
use std::io::{self, BufReader};

use simdlz::frame::{FrameOptions, Reader, Writer};

fn pack(from: &str, to: &str) -> io::Result<()> {
    // Smaller blocks need less memory.
    let options = FrameOptions::new().block_size(16 * 1024)?;
    let mut writer = Writer::new(File::create(to)?, &options);
    io::copy(&mut File::open(from)?, &mut writer)?;
    writer.finish()?; // Without this, the frame is incomplete.
    Ok(())
}

fn unpack(from: &str, to: &str) -> io::Result<()> {
    let mut reader = Reader::new(BufReader::new(File::open(from)?));
    io::copy(&mut reader, &mut File::create(to)?)?;
    Ok(())
}
```

**The content is complete only when the reader returns 0 bytes.** `io::copy` and `read_to_end` wait for that. If the
data is damaged or cut short, you get the good blocks first and then an error. So if `unpack` fails, delete the output
file.

The memory depends on the block size, not on the length of the data. With blocks of 1 MiB, the default, it is at most
233 KiB to compress and 193 KiB to decompress. With blocks of 64 KiB, the default with a dictionary, it is 169 KiB and
129 KiB, and with 4 KiB it is 18 KiB and 9 KiB. With a dictionary, compression needs up to 36 KiB more. The dictionary
itself comes on top: up to 112 KiB to compress and 64 KiB to decompress. Streams can share it.

**For input that you don't trust, set limits.** By default, the length of the content has none:

```rust
use simdlz::frame::{Decoder, Reader};

fn limited<R: std::io::Read>(input: R) -> Reader<R> {
    let mut decoder = Decoder::new();
    decoder.set_max_block_size(16 * 1024); // At most 33 KiB of memory. Larger blocks are an error.
    decoder.set_max_content(100 << 20); // At most 100 MiB of content.
    Reader::with_decoder(input, decoder)
}
```

A limit on the block size also refuses short frames: what counts is the block size that the frame was written with. This
one refuses every frame written with the default of 1 MiB. Whoever writes the data has to set 16 KiB or less.

### Reading from any position

Write the file with an index. Then open it once, and read from it as often as you like:

```rust
use std::fs::File;
use std::io;

use simdlz::frame::{FrameOptions, SeekOptions, Seekable, Writer};

fn pack(from: &str, to: &str) -> io::Result<()> {
    let options = FrameOptions::new().block_size(16 * 1024)?.index(true);
    let mut writer = Writer::new(File::create(to)?, &options);
    io::copy(&mut File::open(from)?, &mut writer)?;
    writer.finish()?;
    Ok(())
}

fn open(path: &str) -> io::Result<Seekable<File>> {
    Seekable::open(File::open(path)?, &SeekOptions::new())
}

fn read_part(file: &Seekable<File>, position: u64, buf: &mut [u8]) -> io::Result<usize> {
    // Fills `buf`, unless the content ends before. For many reads, keep the cursor: it has the working memory.
    file.cursor().read_at(buf, position)
}
```

- Threads can share a `Seekable` without a lock. Each needs its own cursor.
- A small read decompresses a whole block. For small reads, choose small blocks.
- Only the blocks that you read are checked.
- Don't change a file while it is open: a read can then return wrong content without an error.

### More

| To | Use, in `simdlz::frame` |
|---|---|
| compress on several threads, with the same output for the same block size | `ThreadedWriter`, `compress_into` |
| decompress on several threads | `Seekable::decompress_into` |
| compress in async code, or to a buffer of your own | `Encoder` and `Decoder`, which do no I/O |
| use a dictionary in a stream | `Writer::with_dict`, and `Decoder::set_dict` with `Reader::with_decoder` |
| send messages over a connection | `Writer`, and `Reader::single_frame` |
| read the good data behind a damaged part | `Cursor::skip_damage` |
| store a name or a schema with the data | `Writer::add_user_data` |

A thread works on one block at a time, and with several threads the default is 256 KiB. So threads help only if the
content is longer than one block, and they take more processor time in all. The API reference has examples.

## Safety

Invalid input never causes a panic or an out-of-bounds memory access. However, a damaged block, a wrong length or the
wrong dictionary can give wrong data without an error. Use frames or your own checksum to detect corruption. The crate
uses `unsafe` for SIMD and copying; the tests cover truncated, corrupted and random input. Report vulnerabilities as
described in [SECURITY.md](https://github.com/maxpert/simdlz/blob/main/SECURITY.md).

## Documentation and contributing

- API reference: run `cargo doc -p simdlz --all-features --open` in a clone of the repository
- [BENCHMARKS.md](https://github.com/maxpert/simdlz/blob/main/BENCHMARKS.md): all measurements
- [FORMAT.md](https://github.com/maxpert/simdlz/blob/main/FORMAT.md): block and frame format
- [DESIGN.md](https://github.com/maxpert/simdlz/blob/main/DESIGN.md): how it works
- [CHANGELOG.md](https://github.com/maxpert/simdlz/blob/main/CHANGELOG.md): what changed, including format changes
- [CONTRIBUTING.md](https://github.com/maxpert/simdlz/blob/main/CONTRIBUTING.md): reporting bugs and sending changes

## License

[MIT](https://github.com/maxpert/simdlz/blob/main/LICENSE). The block and decoder structure was inspired by
[ZXC](https://github.com/hellobertrand/zxc) by Bertrand Lebonnois and contributors. The dictionary trainer is derived from the one in
[zstd](https://github.com/facebook/zstd). Both are under BSD licences: see
[LICENSE-THIRD-PARTY](https://github.com/maxpert/simdlz/blob/main/LICENSE-THIRD-PARTY).
