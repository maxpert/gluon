//! Slice 059b §4 test 2 (`the design notes`),
//! `Background::Threads`: a bad L0 table under a write load until L0
//! reaches the stop trigger. Before the trigger every write and flush
//! succeeds; at it a write returns `Corruption` naming the table and
//! `gluon-fsck --repair`, with no hang (the whole test runs under a hang
//! guard: a bounded wait on its result, never a sleep); `corrupt_refusals`
//! is above 0 and does not climb while nothing changes (no busy loop);
//! `flush` and `close` work (`isolate_util::named::threads_stop_refuses`).

mod audit_util;
mod bg_util;
mod isolate_util;
mod verify_util;

use isolate_util::named;

#[test]
fn threads_stop_refuses() {
    named::threads_stop_refuses();
}
