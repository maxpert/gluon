# simdlz

`simdlz` is an LZ77-family block compressor for small blocks (1 B to 64 KiB) with an optional shared dictionary
(up to 65,535 B). Its hot loops have NEON, SSE4.2 and AVX2 kernels chosen at run time, and a scalar path defines the
bytes, so the output is identical on every CPU.

- Pure Rust, one dependency (`xxhash-rust`, for the checksums of the optional frame and of saved encoder
  dictionaries). No I/O, no threads, no environment variables, no global state.
- **Corrupt input is an error, never a panic.** Bad arguments return `Err` too.
- **Decoding writes exactly the length you ask for and never outside the buffer you pass.** Padding the
  destination is optional: it only selects the faster path (see [Buffer sizes](#buffer-sizes)).
- **Deterministic.** For one crate version the encoder writes the same bytes on every ISA and platform.
- Blocks are independent. A block stores neither its decoded length nor a checksum; the optional `frame` feature
  adds both.

## Format family

The block format is a fork of [ZXC](https://github.com/hellobertrand/zxc) 1.1.0 (format v9, BSD-3-Clause): the same
sequence layout (token, offset and extras streams, raw or RLE literals), with its own versioned specification
(`FORMAT.md` in the repository), stricter validation, dictionary support and a canonical encoding. ZXC's C library is
used only as a test oracle and benchmark baseline, in the unpublished `simdlz-bench` crate; it is not a dependency.

Why not just use ZXC? `simdlz` is pure Rust (no C build or FFI), has a safe, panic-free API with `Result` errors,
supports shared dictionaries with a built-in trainer, and runs the same algorithm on NEON, SSE4.2, AVX2 and scalar
with identical output. Its encoder also keeps small, cache-sized state: about 21 KiB per thread at 4 KiB blocks plus
a 64 KiB dictionary index shared by all threads, where the C encoder's state is several MiB.

Where SIMD helps:

- **Encoder:** mostly algorithm and memory layout, not vector width. SIMD is used for match extension and the block
  copies; the gains come from a compact one-way dictionary index, a step-function parse and block-sized scratch.
- **Decoder:** SIMD does the literal and match copies and the overlapping-match shuffles, as in the C decoder. The
  speed comes from the loop structure (one contiguous `[dictionary | block]` buffer, no per-copy bound checks in
  the fast loop) rather than from wider vectors: the SIMD levels are only 1.01–1.02× faster than scalar on NEON and
  1.06–1.11× on SSE4.2.

## Supported instruction sets

| Level | Target | Notes |
|---|---|---|
| `Scalar` | everywhere | Defines every byte; the oracle for the SIMD paths |
| `Neon` | aarch64 | |
| `Sse42` | x86-64 | SSE4.2 + popcnt (the kernels use SSE2/SSSE3) |
| `Avx2` | x86-64 | AVX2 + BMI1/BMI2 + LZCNT |

`Isa::detect()` picks the best level the CPU has, once, when a context (`Compressor`, `Decompressor`,
`DictDecompressor`) is built. Choose one explicitly with `with_isa`. There is no environment override.

Version 0.1 needs `std` (no `no_std` build), and big-endian targets are neither built nor tested.

SIMD changes speed, never bytes: the test suite compares every level the CPU has with the scalar path. NEON,
SSE4.2 and scalar have been run and timed on real hardware. The AVX2 kernels are compiled, reviewed and share their
control flow with a scalar test path, have matched the scalar output under emulation, and have not
been run on real hardware.

## Quick start

```rust
// One call, no dictionary. A block does not store its decoded length: keep it yourself.
let block = simdlz::block::compress(data)?;
let back = simdlz::block::decompress(&block, data.len())?;
assert_eq!(back, data);
```

Reusable contexts (one per thread) with a trained dictionary:

```rust
use simdlz::{Compressor, Dict, DictDecompressor, EncoderDict};

// samples: &[&[u8]]. Any bytes are a valid dictionary; training is optional.
let dict_bytes = simdlz::train_dictionary(&samples, simdlz::MAX_DICT_SIZE)?;
let enc_dict = EncoderDict::new(&dict_bytes)?;   // immutable and Send + Sync: share with Arc
let dict = Dict::new(&dict_bytes)?;              // the decode side

let mut c = Compressor::new();
let mut out = vec![0u8; simdlz::compressed_buffer_len(data.len())];
let n = c.compress_block_into(data, Some(&enc_dict), &mut out)?;

let mut d = DictDecompressor::new(&dict);
let bytes: &[u8] = d.decompress_block_ref(&out[..n], data.len())?; // zero-copy: borrows the context's buffer
assert_eq!(bytes, data);
```

`EncoderDict::new` builds the encoder's match index from the dictionary bytes alone. `train_encoder_dictionary`
builds a slightly better one from the training samples, and `EncoderDict::to_bytes` / `from_bytes` save and reload
it. The saved blob is an encoder cache: keep the dictionary bytes too (or recover them with
`Dict::from_encoder_blob`), and rebuild with `EncoderDict::new` if a later release cannot load the blob. Decoders
need only the dictionary bytes (`Dict`).

## Buffer sizes

The block header stores the compressed payload length but **not** `raw_len`, the decoded length. Every decode call
takes `raw_len` from you (or, with the `frame` feature, from the frame header). A wrong `raw_len` is an error
(for example `LengthMismatch`), never a panic.

| Function | Value today | Use |
|---|---|---|
| `max_compressed_len(n)` | `n + 8` | The longest block the encoder writes for `n` input bytes. A `dst` this big always suffices |
| `compressed_buffer_len(n)` | `n + 136` | With a `dst` at least this long, `compress_block_into` encodes straight into `dst`. A shorter one (down to `max_compressed_len`) works through one extra internal copy |
| `decompressed_buffer_len(n)` | `n + 192` | With a `dst` at least this long, `decompress_block_into` decodes straight into `dst` at full speed, using the bytes past `n` as working room |

All three are `const fn`s and saturate instead of overflowing. The padding amounts are implementation details:
call the functions rather than hard-coding the numbers.

`decompress_block_into(src, raw_len, dst)` accepts **any** `dst.len() >= raw_len` and returns `raw_len`:

- **Padded `dst`** (`dst.len() >= decompressed_buffer_len(raw_len)`): the fast path. Bytes of `dst` past `raw_len`
  are scratch and unspecified afterwards.
- **Shorter than `decompressed_buffer_len(raw_len)`** (for example exactly `raw_len`): a slower, careful path that
  touches only `dst[..raw_len]`. Use it when the destination is a slice of a larger buffer that you cannot pad.
- `dst` shorter than `raw_len`: `Err(OutputTooSmall)`.

On error the contents of `dst` are unspecified. The `append` variants (`compress_block_append`,
`decompress_block_append`) write into a `Vec<u8>`, never clear it, and manage their own working room.
With a non-empty dictionary, `DictDecompressor::decompress_block_into` decodes in the context's own
`[dictionary | block]` buffer and copies `raw_len` bytes out, whatever `dst.len()` is (an empty dictionary takes the
`Decompressor` paths); `decompress_block_ref` skips that copy.

```rust
let mut dec = simdlz::Decompressor::new();

// Fast path: pad the destination.
let mut dst = vec![0u8; simdlz::decompressed_buffer_len(raw_len)];
dec.decompress_block_into(&block, raw_len, &mut dst)?;
let decoded = &dst[..raw_len];

// Exact size: also works, through the careful path.
let mut exact = vec![0u8; raw_len];
dec.decompress_block_into(&block, raw_len, &mut exact)?;
```

## API at a glance

| Type | Role |
|---|---|
| `Compressor` | Encode context (per thread): `compress_block_into`, `compress_block_append`, `with_level`, `with_isa` |
| `Decompressor` | Decode context without a dictionary: `decompress_block_into`, `decompress_block_append` |
| `DictDecompressor` | Decode context bound to a dictionary: `decompress_block_into`, zero-copy `decompress_block_ref`, `rebind` |
| `Dict`, `EncoderDict` | Immutable dictionaries for decoding and encoding (`Send + Sync`) |
| `block` | One-call helpers (a context per call) |
| `frame` | Feature `frame`: a self-describing container of blocks |
| `Isa` | `detect`, `is_available`, `name` |

Every object reports the heap it holds with `memory_bytes()`. Contexts grow their scratch to the largest block seen
(or the size you `reserve`) and do not allocate afterwards.

## The `frame` feature

```toml
simdlz = { version = "0.1", features = ["frame"] }
```

`simdlz::frame` wraps independent blocks in a small self-describing container: magic, version, content size,
optional dictionary id and a content checksum (both the low 32 bits of XXH3-64). `frame::compress(src, dict, &opts)` and
`frame::decompress(src, dict, max_size)` handle content larger than one block; `max_size` caps the allocation that
a hostile header can ask for. Use it when you have no framing of your own and want integrity checking. Without it,
you store the block length and `raw_len` yourself.

## Safety model

- Every decode entry returns `Err` for input that is not a valid block of exactly the requested length. It never
  panics, never loops without progress and never writes outside the destination. Every size and parameter is
  validated: empty or oversize input, an oversize dictionary, a small destination and bad training parameters are
  all errors.
- `unsafe` is confined to the SIMD kernels and the code that drives them: the encoder, the decode loops (including
  RLE literal expansion), the replay build of the encoder-dictionary index, and the dispatch glue. Every `unsafe`
  block carries a `// SAFETY:` comment. The frame, the dictionary trainer (`train_dictionary`) and the validation of
  every input are safe Rust.
- Decoders are tested against a reference model, against each other across ISAs, and with mutated input
  (truncation, bit flips) with canaries around every buffer.
- **A decoder is not an integrity check.** A damaged block can decode without error to wrong bytes: the 8-byte block
  header has a check byte, the payload does not. Use the `frame` checksum or your own.

## Performance

Measured against the C reference implementation of ZXC (decode) and LZ4 with a trained dictionary (encode), one
thread, **4 KiB blocks**, six corpora (English text, XML, a chemical database, database pages, a source-code
tarball and JSON event logs) and dictionaries of 0, 16 KiB and 64 KiB. Each figure is the ratio of simdlz's time to
the C library's, from the same run, so **lower is better and below 1.00 means simdlz is faster**. The ranges span
every corpus and dictionary size, so they include both the best and the worst cell. The laptops were shared with
other work, so differences of a few percent are noise; expect the ratios, not absolute times, to carry over.

| Time, simdlz / reference | Apple M-series laptop (NEON) | Intel Ivy Bridge laptop (SSE4.2) |
|---|---|---|
| Decode with a dictionary into a slice, vs ZXC (C) | 0.91 – 1.00 | 0.97 – 1.09 |
| Decode without a dictionary into a padded `dst`, vs ZXC (C) | 0.77 – 0.92 | 0.98 – 1.05 |
| Encode with a dictionary, vs LZ4 (C) with a dictionary | 0.48 – 0.92 | 0.70 – 1.01 |
| Encode without a dictionary, vs LZ4 (C) | 0.24 – 1.22 | 0.52 – 1.52 |

- Decode is within about 10% of the C ZXC decoder on Intel and faster on Apple, through a safe, bounds-checked API. `decompress_block_ref` also
  skips the copy-out.
- The LZ4 encode ranges are wide because LZ4's speed varies more across corpora than simdlz's does.
- The Apple figures come from an earlier revision of the codec than the Intel figures.
- To reproduce, use the `simdlz-bench` crate in the repository (it needs a C toolchain and is not published); the README there gives the commands.

## Minimum supported Rust version

Rust **1.95**. It is raised only in a minor release.

## Licence

MIT (`LICENSE`). The block format is derived from [ZXC](https://github.com/hellobertrand/zxc) 1.1.0
(BSD-3-Clause) and the decoder ports the structure of its decode loop; the ZXC notice is reproduced in
`LICENSE-THIRD-PARTY`. No ZXC C source is included.
