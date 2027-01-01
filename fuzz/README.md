# Fuzz targets

[libFuzzer](https://llvm.org/docs/LibFuzzer.html) targets for Gluon's log and manifest. They check that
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
| `wal` | one or two linked log segments with batches, the log floor, `LastSeq` and the open's options | every segment header and record, with the store's key; one input byte can choose a record to leave damaged |
| `manifest` | `CURRENT`, the manifest header and records of edits, with two real tables and a log beside them | all of them; one input byte can choose a record to leave damaged |

## Running

`.cargo/config.toml` builds for Apple silicon (`aarch64-apple-darwin`). On another host, pass
`--target` to `cargo build` and change the path below to match.

From this directory:

```sh
export ASAN_OPTIONS=detect_odr_violation=0:quarantine_size_mb=16
cargo +nightly build --release
t=wal   # or manifest
mkdir -p target/corpus/$t target/artifacts
target/aarch64-apple-darwin/release/$t target/corpus/$t \
  -max_total_time=180 -max_len=1024 -timeout=5 -rss_limit_mb=1024 \
  -artifact_prefix=target/artifacts/ -print_final_stats=1
```

An empty corpus directory is filled with seeds from the engine's own builders. Pass a crash file
in place of the directory to replay it; `-minimize_crash=1 -runs=100000` shrinks it.

Both targets open a whole store on an in-memory file system and limit memory themselves, so do
not pass `-malloc_limit_mb`.

Each compares the engine with a second reader, written in the target from
[FORMAT.md](../FORMAT.md). Where the two differ, the engine, the reader or the specification is
wrong. Accepted differences are marked `Known` in the target.
