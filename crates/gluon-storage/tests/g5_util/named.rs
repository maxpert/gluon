//! The tests the canaries name (`tests/g5_canary.rs`), as plain functions:
//! `g5_counts.rs` and `g5_corruption.rs` run them as `#[test]`s, and the
//! canary file runs them with a bug planted.

use std::collections::BTreeSet;

use gluon_storage::Error;
use gluon_storage::key::MAX_SEQ;

use super::*;

/// Acceptance 1, row "Inline, group run `g` + 1, cold": one read of `g` +
/// 2 pages, with only the key page verified and admitted. At `g` = 0, 1
/// and 4, on groups whose run is exactly `g` + 1 (`R` = `g` + 1).
pub fn cold_inline_group_read_verifies_and_admits_only_the_key_page() {
    for g in GAPS {
        let fx = small_runs(usize::from(g) + 1);
        let groups: BTreeSet<u32> = fx.groups_with_run(u64::from(g) + 1).into_iter().collect();
        let keys: Vec<(u32, Vec<u8>)> = keys_where(&fx, is_inline)
            .into_iter()
            .filter(|(o, _)| groups.contains(o))
            .collect();
        assert!(
            keys.len() >= 8,
            "{}: test bug: {} inline keys in groups of run {}",
            fx.name,
            keys.len(),
            g + 1
        );
        for (o, k) in keys.iter().step_by(keys.len() / 8) {
            let ctx = format!("{}: inline key, group {o} (run {})", fx.name, g + 1);
            let mut cache = G5Cache::new();
            let x = check_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
            let p = fx.geo.page[*o as usize];
            assert_eq!(
                x.reads,
                vec![(p, u64::from(g) + 2)],
                "{ctx}: one read of the whole group"
            );
            assert_eq!(
                x.admitted,
                BTreeSet::from([(p, PageClass2::Key)]),
                "{ctx}: only the key page admitted"
            );
        }
    }
}

/// Acceptance 1, row "Run, group run `g` + 1, cold": one read of `g` + 2
/// pages; the key page and the value's one or two run pages verified and
/// admitted, the other run pages read-through.
pub fn cold_run_group_read_admits_the_key_page_and_the_needed_run_pages() {
    for g in GAPS {
        let fx = small_runs(usize::from(g) + 1);
        let groups: BTreeSet<u32> = fx.groups_with_run(u64::from(g) + 1).into_iter().collect();
        let keys: Vec<(u32, Vec<u8>)> = keys_where(&fx, is_run)
            .into_iter()
            .filter(|(o, _)| groups.contains(o))
            .collect();
        let (mut one, mut two) = (0, 0);
        for (o, k) in keys.iter().step_by((keys.len() / 40).max(1)) {
            let ctx = format!("{}: run key, group {o} (run {})", fx.name, g + 1);
            let f = fx.locate(k, MAX_SEQ).found.unwrap();
            let need = needed_pages(&f);
            match need.len() {
                1 => one += 1,
                2 => two += 1,
                n => panic!("{ctx}: test bug: a 1,000 B value on {n} pages"),
            }
            let mut cache = G5Cache::new();
            let x = check_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
            let p = fx.geo.page[*o as usize];
            assert_eq!(
                x.reads,
                vec![(p, u64::from(g) + 2)],
                "{ctx}: one read of the whole group"
            );
            let mut want = BTreeSet::from([(p, PageClass2::Key)]);
            want.extend(need.iter().map(|&q| (q, PageClass2::Run)));
            assert_eq!(x.admitted, want, "{ctx}: the key page and the needed pages");
        }
        assert!(
            one >= 3 && (g == 0 || two >= 3),
            "{}: test bug: {one} one-page and {two} two-page values in groups of run {}",
            fx.name,
            g + 1
        );
    }
}

/// Acceptance 3, "a bad read-through page": a `get` that does not need it
/// succeeds and leaves it non-resident; a later `get` that needs it fails
/// with `Corruption`, and it is still not resident. At `g` = 0, 1 and 4,
/// for the last run page of a group of run `g` + 1, read whole for an
/// inline key of the group.
pub fn a_bad_read_through_page_does_not_fail_a_get_that_does_not_need_it() {
    for g in GAPS {
        let base = small_runs(usize::from(g) + 1);
        let groups: BTreeSet<u32> = base.groups_with_run(u64::from(g) + 1).into_iter().collect();
        let inline: Vec<(u32, Vec<u8>)> = keys_where(&base, is_inline)
            .into_iter()
            .filter(|(o, _)| groups.contains(o))
            .collect();
        let runs = keys_where(&base, is_run);
        let mut cases = 0;
        for (o, k) in inline.iter().step_by((inline.len() / 6).max(1)) {
            let p = base.geo.page[*o as usize];
            let q = p + g as u32 + 1;
            // A key of the group whose value lies on page q.
            let Some((_, needs_q)) = runs.iter().find(|(o2, k2)| {
                o2 == o && needed_pages(&base.locate(k2, MAX_SEQ).found.unwrap()).contains(&q)
            }) else {
                continue;
            };
            cases += 1;
            let fx = base.flipped(u64::from(q) * PS + 123, 0x10);
            let ctx = format!("{}: group {o}, run page {q} corrupt, gap {g}", fx.name);
            let mut cache = G5Cache::new();
            let got = run_get(&fx, &mut cache, k, MAX_SEQ, g, &ctx);
            assert!(
                ok_or_corruption(&fx, &got, k, MAX_SEQ, &ctx),
                "{ctx}: a get of inline {} (which does not need page {q}) failed",
                show(k)
            );
            assert_eq!(
                got.reads,
                vec![(p, u64::from(g) + 2)],
                "{ctx}: the inline get reads the whole group"
            );
            assert_eq!(got.checks, 1, "{ctx}: only the key page is verified");
            assert!(
                !cache.holds(q, PageClass2::Run),
                "{ctx}: the read-through page {q} is resident"
            );
            let got = run_get(&fx, &mut cache, needs_q, MAX_SEQ, g, &ctx);
            assert!(
                matches!(got.result, Err(Error::Corruption(_))),
                "{ctx}: a get of {} needs page {q}: want Corruption, got {:?} ({} B)",
                show(needs_q),
                got.result.as_ref().map(|f| f.map(|f| f.seq)),
                got.value.len()
            );
            assert!(
                !cache.holds(q, PageClass2::Run),
                "{ctx}: the bad page {q} is resident after the failed get"
            );
        }
        assert!(cases >= 2, "{}: test bug: {cases} cases", base.name);
    }
}
