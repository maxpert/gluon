# Interleaving models

[loom](https://docs.rs/loom) models of `gluon-sys` (slice TST-3). The crate is outside the main
workspace, with a lock file of its own. A model includes the engine's source file by `#[path]` and
gives it loom's atomics through `super::sync`, so it checks the code that ships, not a copy.

```sh
scripts/heavy cargo test --manifest-path crates/gluon-sys/models/Cargo.toml --release \
  --test free_list -- --nocapture
```

It prints the number of interleavings it ran.
