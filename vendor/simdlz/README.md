# simdlz

[![CI](https://github.com/maxpert/simdlz/actions/workflows/ci.yml/badge.svg)](https://github.com/maxpert/simdlz/actions/workflows/ci.yml)

Fast, SIMD-first compression for small blocks, in Rust.

`simdlz` is for data that is stored in small pieces and read back one piece at a time, such as database pages, cache
entries and messages. Each block holds 1 byte to 64 KiB and is decompressed on its own. In the benchmarks below, it is on
average faster than LZ4, with smaller output.

The format is its own: `simdlz` can't read or write LZ4 or zstd data. If size matters more than speed, use zstd.

- Shared dictionaries for small blocks, with a built-in trainer
- NEON, SSE4.2 and AVX2, selected at run time, with a portable fallback
- The same output on every CPU
- Optional frame format with checksums, for data of any size (`frame` feature)
- No C code

**Status:** beta. The API and the formats can change before 0.1.0, so don't use it for data you need to keep.

## Benchmarks

Geometric mean over 13 files: the 12 of the [Silesia corpus](https://sun.aei.polsl.pl/~sdeor/index.php?page=silesia) and
JSON from [GH Archive](https://www.gharchive.org/), in 4 KiB blocks on one core of an Apple M3 Pro:

| Compressor | Ratio | Compression | Decompression |
|---|---:|---:|---:|
| **simdlz** | **1.67** | **1,313 MB/s** | **13,953 MB/s** |
| LZ4 1.10 -1 | 1.62 | 904 MB/s | 5,015 MB/s |
| ZXC 1.1 -3 | 1.49 | 818 MB/s | 12,431 MB/s |
| zstd 1.6 -1 | 2.18 | 398 MB/s | 954 MB/s |

With a 64 KiB dictionary, which is not counted in the ratio:

| Compressor | Ratio | Compression | Decompression |
|---|---:|---:|---:|
| **simdlz** | **2.01** | **1,082 MB/s** | **13,658 MB/s** |
| LZ4 1.10 -1 | 1.94 | 893 MB/s | 5,604 MB/s |
| ZXC 1.1 -3 | 2.01 | 177 MB/s | 8,088 MB/s |
| zstd 1.6 -1 | 2.52 | 399 MB/s | 1,310 MB/s |

Results depend on the data and the CPU. The blocks are read in file order; in random order, decompression is slower. On
the Intel CPU we tested, the lead over LZ4 is smaller, and ZXC decompresses faster without a dictionary. See
[BENCHMARKS.md](https://github.com/maxpert/simdlz/blob/main/BENCHMARKS.md) for Intel, random order, other block
sizes and each file.

## Installation

Requires Rust 1.95 or later. `no_std` and big-endian targets are not supported. CI tests Linux (x86-64, 32-bit x86 and
ARM64) and macOS (ARM64). Not on crates.io yet, so add it from Git:

```toml
[dependencies]
simdlz = { git = "https://github.com/maxpert/simdlz" }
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

To process many blocks, reuse a `Compressor` and a `Decompressor`:

```rust
use simdlz::{Compressor, Decompressor};

fn round_trip(blocks: &[&[u8]]) -> Result<(), simdlz::Error> {
    let mut compressor = Compressor::new();
    let mut decompressor = Decompressor::new();
    let (mut packed, mut unpacked) = (Vec::new(), Vec::new());

    for data in blocks {
        packed.clear();
        unpacked.clear();
        compressor.compress_block_append(data, None, &mut packed)?;
        decompressor.decompress_block_append(&packed, data.len(), &mut unpacked)?;
        assert_eq!(&unpacked, data);
    }
    Ok(())
}
```

Larger blocks compress better, but a block must be decompressed whole. Choose the size you usually read at once.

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

Frames hold data of any size and store the lengths for you. By default, each block has a checksum that detects
accidental damage, but not deliberate changes. Compression and decompression work in memory; there is no streaming API
yet. Enable the `frame` feature:

```toml
simdlz = { git = "https://github.com/maxpert/simdlz", features = ["frame"] }
```

```rust
use simdlz::frame::{self, FrameOptions};

fn main() -> Result<(), simdlz::Error> {
    let data = b"content of any size ".repeat(10_000);
    let packed = frame::compress(&data, None, &FrameOptions::new())?;
    // The last argument is the most output you accept: larger content is an error.
    let back = frame::decompress(&packed, None, 1 << 20)?;
    assert_eq!(back, data);
    Ok(())
}
```

## Safety

Invalid input never causes a panic or an out-of-bounds memory access. However, a damaged block, a wrong length or the
wrong dictionary can give wrong data without an error. Use frames or your own checksum to detect corruption. The crate
uses `unsafe` for SIMD and copying; the tests cover truncated, corrupted and random input. Report vulnerabilities as
described in [SECURITY.md](https://github.com/maxpert/simdlz/blob/main/SECURITY.md).

## Documentation and contributing

- API reference: run `cargo doc -p simdlz --all-features --open` in a clone of the repository
- [FORMAT.md](https://github.com/maxpert/simdlz/blob/main/FORMAT.md): block and frame format
- [DESIGN.md](https://github.com/maxpert/simdlz/blob/main/DESIGN.md): how it works
- [CHANGELOG.md](https://github.com/maxpert/simdlz/blob/main/CHANGELOG.md): what changed, including format changes
- [CONTRIBUTING.md](https://github.com/maxpert/simdlz/blob/main/CONTRIBUTING.md): reporting bugs and sending changes

## License

[MIT](https://github.com/maxpert/simdlz/blob/main/LICENSE). The block and decoder structure was inspired by
[ZXC](https://github.com/hellobertrand/zxc) by Bertrand Lebonnois and contributors. The dictionary trainer is derived from the one in
[zstd](https://github.com/facebook/zstd). Both are under BSD licences: see
[LICENSE-THIRD-PARTY](https://github.com/maxpert/simdlz/blob/main/LICENSE-THIRD-PARTY).
