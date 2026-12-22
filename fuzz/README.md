# Fuzz targets

libFuzzer targets for the rule "corrupt input is an error, never a panic, an out-of-bounds access
or an unbounded allocation" (production-readiness TST-2). The crate is outside the main workspace
and needs a nightly toolchain, not `cargo-fuzz`: `.cargo/config.toml` holds the flags.

| Target | Input | Reseals |
|---|---|---|
| `packed` | a packed value's `raw_len`, block type and payload, with a dictionary slot | the block header (`comp_len`, check byte); optionally `raw_len` and the zero tail |
| `key_pages` | a runs or interleaved key page and its table's context | the page trailer; optionally the tags, hints and `prefix16` |
| `footer` | a table's footer page and its page count | the page trailer; optionally the identity, the section tiling and the reserved bytes |
| `index_pages` | an index page, its level and the footer fields it is checked against | the page trailer; optionally the tags, hints and `prefix16` |
| `wal` | one or two linked log segments with batches, the log floor, `LastSeq` and the open's options | every segment header and record, with the store's key; a control byte leaves one broken, unknown or cut |
| `manifest` | `CURRENT`, the manifest header and records of edits, with two real tables and a log beside them | all of them; a control byte leaves one broken, unknown or cut |
| `get_map` | up to 8 get-map pages, the key page count and first page they are checked against, and an interleaved table to read with them | the page trailers; optionally each page's header |

From this directory, with `$ram` a RAM disk (`the guidelines`):

```sh
export CARGO_TARGET_DIR=$ram/target TMPDIR=$ram/tmp
export ASAN_OPTIONS=detect_odr_violation=0:quarantine_size_mb=16
../scripts/heavy cargo +nightly build --release
t=packed   # or another target
mkdir -p $ram/corpus/$t $ram/artifacts
../scripts/heavy $ram/target/aarch64-apple-darwin/release/$t $ram/corpus/$t \
  -max_total_time=180 -max_len=4090 -timeout=5 -rss_limit_mb=1024 -malloc_limit_mb=1 \
  -artifact_prefix=$ram/artifacts/ -print_final_stats=1
```

An empty corpus directory is filled with seeds from the engine's own builders. Pass a crash file
in place of the directory to replay it; `-minimize_crash=1 -runs=100000` shrinks it.

`wal` and `manifest` open a whole store on `SimFs`, about 800 and 2,000 inputs a second, so give them
`-max_len=1024`. Each compares the engine with a second reader, written in the target from
`FORMAT.md`: where the two differ, one of them or the format is wrong. Known differences are
marked `Known` in the target. They bound
memory themselves (`Meter` in `src/store.rs`); leave out `-malloc_limit_mb`. Their planted bugs
go into the engine, in a scratch copy: a check removed from `wal.rs` or `manifest.rs`.

`--features plant` puts a missing bounds check, and `--features plant-alloc` an allocation sized
from an unchecked field (`packed` only), in this crate's own code: the fuzzer must find each
within a minute. `wal` and `manifest` have no such feature.
