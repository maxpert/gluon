//! `gluon-fsck <dir> [--json]` (slice 059, spec §2.2): opens the store with
//! `Options::read_only`, runs `Db::verify` and prints the report. Exit codes:
//! 0 clean, 1 problems, 2 the store cannot be opened.
//!
//! Red-commit stub: exits 0.

fn main() {}
