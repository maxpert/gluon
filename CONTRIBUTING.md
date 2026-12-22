# Contributing to Gluon

Bug reports, fixes and improvements are welcome. For a large change, open an issue first so that the approach can be discussed. Changes to the on-disk format always need that discussion.

## Getting started

You need a Unix system and a stable Rust toolchain, 1.95 or later.

```sh
git clone https://github.com/maxpert/gluon.git
cd gluon
cargo build --release
```

| Path | Contents |
|---|---|
| `crates/gluon-storage` | The storage engine, and the `gluon-fsck` tool |
| `crates/gluon-simd` | SIMD code, with a scalar version of each function |
| `crates/gluon-sys` | Low-level code that needs `unsafe` |
| `crates/gluon-bench` | The [benchmark and soak tools](crates/gluon-bench/README.md) |
| `crates/gluon-lab` | Experiments. The engine does not depend on it |
| `fuzz` | [Fuzz targets](fuzz/README.md) |
| `vendor/simdlz` | The compression codec, vendored. Do not edit it here |

## Before you submit

Run the formatter, the linter, and the tests for the code you changed:

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test -p gluon-storage --release --test crash    # one test file
cargo test -p gluon-storage --release --lib wal::     # unit tests of one module
```

CI runs the whole suite, which takes much longer:

```sh
cargo test --workspace --release
```

Please include a test with every fix or feature, and add user-visible changes to [CHANGELOG.md](CHANGELOG.md).

## Test tools

**Crash tests** run the engine on a simulated file system that loses power at a chosen moment. Each run is determined by a seed:

```sh
GLUON_CRASH_SEEDS=20 cargo test -p gluon-storage --release --test crash     # number of seeds
GLUON_CRASH_SEED=1234 cargo test -p gluon-storage --release --test crash    # replay one seed
```

**SIMD tests** compare each SIMD function with its scalar version. `GLUON_SIMD` selects the level (`scalar`, `neon`, `sse42`, `avx2` or `avx512`). A level that your CPU lacks is an error.

```sh
cargo run -p gluon-simd --example levels
GLUON_SIMD=scalar cargo test -p gluon-simd
```

There are also [fuzz targets](fuzz/README.md), [concurrency models](crates/gluon-sys/models/README.md) and a [soak test](crates/gluon-bench/README.md#gluon-soak).

## Code rules

- **File I/O goes through the `fs::Fs` trait.** The engine does not use `std::fs`, the wall clock or unseeded randomness directly, so that crash tests can be replayed.
- **Corrupt input is an error, never a panic.** Check every length and offset read from disk before using it.
- **Keep the durability order.** Acknowledge a synced write only after the sync. Delete a file only after the synced manifest edit that drops it.
- **`unsafe` is limited** to `gluon-simd`, `gluon-sys` and measurement code in `gluon-bench`. Each block needs a `// SAFETY:` comment.
- **SIMD changes speed, never results.** Every SIMD function has a scalar version and a test that compares the two.
- **Memory is budgeted.** Charge new in-memory structures to `Options::memory_budget`.
- **[FORMAT.md](FORMAT.md) describes every byte on disk.** Update it together with any format change.
- **Documentation is tested.** The option tables in [README.md](README.md#settings) and [COMPRESSION.md](COMPRESSION.md#settings) must match the code. `cargo test -p gluon-storage --release --test docs_sync` checks them.

## License

Gluon is licensed under the [Apache License 2.0](LICENSE). As section 5 of the license says, contributions you submit are under the same terms unless you state otherwise.
