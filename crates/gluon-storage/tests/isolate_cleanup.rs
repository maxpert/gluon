//! Slice 059b §4 test 5 (`the design notes`),
//! the deterministic case: after a failed job (a corrupt input read after
//! the job created outputs), no output of that job remains (the creates it
//! made are gone, and the directory lists only the tables the manifest
//! names), the WAL is intact, and a reopen recovers every acknowledged
//! write (`isolate_util::named::failed_job_leaves_no_output`). The crash
//! test over the same path is `tests/isolate_crash.rs`.

mod audit_util;
mod bg_util;
mod isolate_util;
mod verify_util;

use isolate_util::named;

#[test]
fn failed_job_leaves_no_output() {
    named::failed_job_leaves_no_output();
}
