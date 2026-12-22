//! Races around zeroing, deterministic through hooks (no sleep, no timeout).
//! The cases are in `seq0_util/race.rs`.
//!
//! Run: `cargo test -p gluon-storage --release --test seq0_race`.

mod bg_util;
mod seq0_util;

#[path = "seq0_util/race.rs"]
mod race;

#[test]
fn s4_2_1_snapshot_taken_after_oldest_before_the_merge() {
    race::snapshot_taken_mid_merge();
}

#[test]
fn s4_2_2_snapshot_released_mid_merge() {
    race::snapshot_released_mid_merge();
}

#[test]
fn s4_2_3_stalled_reader_never_sees_a_zeroed_fill() {
    race::stalled_reader();
}
