//! Slice 045, acceptance 4 (**tag-pass differential**) and Contents 3:
//! the per-key pass computes its tag hashes four entries at a time,
//! interleaved, and each tag byte stays exactly `tag(key_hash(key))`
//! (persisted hashes stay XXH3-64).
//!
//! - `tag_pass_matches_tag_of_key_hash`: `page::testing::tag_pass`
//!   against `tag(key_hash(k))` per key at every key length `0..=1,024`,
//!   at `n` = 1, 15, 16, 17 and 256, with distinct keys, shared prefixes,
//!   ties (equal keys) and lengths mixed across the four lanes. Its output
//!   starts as the complement of the right tags, so a skipped lane fails.
//! - `a_flipped_tag_of_any_entry_is_corruption`: the verifier with the
//!   batched pass rejects a key page whose tag of any entry (every lane of
//!   every batch, the last partial batch included) is flipped and the
//!   page resealed, at every SIMD level this CPU has; intact pages pass.
//! - `every_key_of_the_tag_fixture_reads_back`: every key of a table
//!   with keys of 0 to 1,024 bytes, head ties and shared prefixes reads
//!   back through `get_value_gap` (a guard: the batched pass accepts the
//!   pages the writer builds).
//!
//! Run it under `GLUON_SIMD=scalar` as well (the acceptance asks for both):
//!
//! ```sh
//! GLUON_SIMD=scalar scripts/heavy cargo test -p gluon-storage --release --test getcpu_tags
//! ```

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;

use gluon_storage::key::MAX_SEQ;
use gluon_storage::table2::PageCache;

use g5_util::{model_get, show};
use getcpu_util::named;

#[test]
fn tag_pass_matches_tag_of_key_hash() {
    named::tag_pass_matches_tag_of_key_hash();
}

#[test]
fn a_flipped_tag_of_any_entry_is_corruption() {
    named::a_flipped_tag_of_any_entry_is_corruption();
}

#[test]
fn every_key_of_the_tag_fixture_reads_back() {
    let fx = named::tag_fixture();
    assert!(
        fx.geo.groups() >= 10,
        "test bug: {} key pages",
        fx.geo.groups()
    );
    let mut cache = PageCache::new();
    for e in &fx.entries {
        for g in [0u8, 1] {
            let ctx = format!(
                "{}: get {} at seq {}, gap {g}",
                fx.name,
                show(&e.key),
                e.seq
            );
            let mut out = Vec::new();
            let f = fx
                .table
                .get_value_gap(&e.key, e.seq, &mut cache, &mut out, g)
                .unwrap_or_else(|err| panic!("{ctx}: {err}"))
                .unwrap_or_else(|| panic!("{ctx}: not found"));
            let want = model_get(&fx.entries, &e.key, e.seq).unwrap();
            assert_eq!(f.seq, want.seq, "{ctx}");
            assert!(out == want.value, "{ctx}: a wrong value");
        }
        cache.clear();
    }
    // Absent keys next to every key: found nowhere.
    for e in fx.entries.iter().step_by(3) {
        let mut k = e.key.clone();
        k.push(0x00);
        if k.len() > 1_024 || model_get(&fx.entries, &k, MAX_SEQ).is_some() {
            continue;
        }
        let mut out = Vec::new();
        let f = fx
            .table
            .get_value_gap(&k, MAX_SEQ, &mut cache, &mut out, 1)
            .unwrap_or_else(|err| panic!("{}: get absent {}: {err}", fx.name, show(&k)));
        assert!(f.is_none(), "{}: absent {} found", fx.name, show(&k));
    }
}
