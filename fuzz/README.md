# Fuzz targets

[libFuzzer](https://llvm.org/docs/LibFuzzer.html) targets for Gluon's decoders. They check that
corrupt input is reported as an error, and never causes a panic, an out-of-bounds access or an
unbounded allocation.

The crate is outside the main workspace. It needs a nightly toolchain but not `cargo-fuzz`:
`.cargo/config.toml` holds the compiler flags.

## Targets

A mutated input would nearly always fail its checksum first. So each target recomputes the
checksums before decoding, and the fuzzer reaches the code behind them. The last column says what
is recomputed.

| Target | Input | Recomputed |
|---|---|---|
| `packed` | a packed value's `raw_len`, op count and the rest of its block, with a dictionary slot | the block header; optionally `raw_len`, so that the lengths of the ops add up |
| `key_pages` | a runs or interleaved key page and its table's context | the page trailer; optionally the tags, hints and `prefix16` |
| `footer` | a table's footer page and its page count | the page trailer; optionally the identity, the section tiling and the reserved bytes |
| `index_pages` | an index page, its level and the footer fields it is checked against | the page trailer; optionally the tags, hints and `prefix16` |
| `wal` | one or two linked log segments with batches, the log floor, `LastSeq` and the open's options | every segment header and record, with the store's key; a control byte leaves one broken, unknown or cut |
| `manifest` | `CURRENT`, the manifest header and records of edits, with two real tables and a log beside them | all of them; a control byte leaves one broken, unknown or cut |
| `get_map` | up to 8 get-map pages, the key page count and first page they are checked against, and an interleaved table to read with them | the page trailers; optionally each page's header |

## Running

`.cargo/config.toml` builds for Apple silicon (`aarch64-apple-darwin`). On another host, pass
`--target` to `cargo build` and change the path below to match.

From this directory:

```sh
export ASAN_OPTIONS=detect_odr_violation=0:quarantine_size_mb=16
cargo +nightly build --release
t=packed   # or another target
mkdir -p target/corpus/$t target/artifacts
target/aarch64-apple-darwin/release/$t target/corpus/$t \
  -max_total_time=180 -max_len=4090 -timeout=5 -rss_limit_mb=1024 -malloc_limit_mb=1 \
  -artifact_prefix=target/artifacts/ -print_final_stats=1
```

An empty corpus directory is filled with seeds from the engine's own builders. Pass a crash file
in place of the directory to replay it; `-minimize_crash=1 -runs=100000` shrinks it.

### `wal` and `manifest`

These two open a whole store on an in-memory file system, so they are slower. Run them with
`-max_len=1024`, and without `-malloc_limit_mb`, because they limit memory themselves.

Each compares the engine with a second reader, written in the target from
[FORMAT.md](../FORMAT.md). Where the two differ, the engine, the reader or the specification is
wrong. Accepted differences are marked `Known` in the target.

## Testing the fuzzer

`--features plant` puts a missing bounds check, and `--features plant-alloc` an allocation sized
from an unchecked field (`packed` only), in this crate's own code. A working fuzzer
finds each within a minute. `wal` and `manifest` have no such feature. To test those, remove a check
from `wal.rs` or `manifest.rs` in a scratch copy of the engine.
