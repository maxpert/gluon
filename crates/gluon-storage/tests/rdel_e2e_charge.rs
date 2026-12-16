//! Slice 049d §4.7 (`the design notes`;
//! 049a low 2 and G2): `engine_charges_before_section_decode`, four loads
//! through `Db`, each holding the list's charge before the read it decodes
//! and allocating no byte of the list before it; and the metadata share
//! equal to the tables' charges after each load. The method is in
//! `rdel_e2e_util/charge_cases.rs` (shared with `rdel_e2e_canary.rs`).
//!
//! The binary installs 049a's counting allocator (`rdel_fmt_util/alloc.rs`).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_e2e_charge`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_e2e_util;
mod rdel_fmt_util;
mod rdel_util;

#[path = "rdel_fmt_util/alloc.rs"]
mod alloc;
#[path = "rdel_e2e_util/charge_cases.rs"]
mod charge_cases;

#[test]
fn engine_charges_before_section_decode() {
    charge_cases::engine_charges_before_section_decode();
}
