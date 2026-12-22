# Concurrency models

[loom](https://docs.rs/loom) models of the lock-free code in `gluon-sys`. Loom runs a small
program under every thread interleaving, to find bugs that ordinary tests hit only by luck.

The models include the engine's own source file and swap in loom's atomics, so they check the code
that ships, not a copy. This crate is outside the main workspace and has its own lock file.

From the repository root:

```sh
cargo test --manifest-path crates/gluon-sys/models/Cargo.toml --release \
  --test free_list -- --nocapture
```

The output includes the number of interleavings that were run.
