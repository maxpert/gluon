//! Slice 060 §4.1 (`the design notes`):
//! sequence numbers zeroed at the bottom level (change (a), rule §2.1),
//! end to end on `SimFs`, with `Options::lean_pages` set. The rule and the
//! interface are in `seq0_util/mod.rs`; the cases in `seq0_util/cases.rs`.
//!
//! Every case is red at the red commit: `lean_pages` exists but nothing
//! reads it, so nothing is zeroed and the bottom's stored seqs (or the
//! `NO_VEND` layout, or the entry cache's `vseq`) differ from the rule's.
//! 4.1.9 and 4.1.10 also hold the reads to the model, which they may meet
//! already: their red part is the zeroing they check first.
//!
//! Review round 1 adds `r1_*`: finding 1 (repair copies zeroed entries
//! with no original bound) is red on the round-1 code; finding 2 (a
//! re-compaction of zeroed inputs keeps the inputs' bound) is a guard,
//! green on it, that fails when `zero_bound` is lost.
//!
//! Seeds: 4.1.1 runs `0..GLUON_SEQ0_SEEDS` (default 4), or the one seed
//! `GLUON_SEQ0_SEED`. Run:
//! `scripts/heavy cargo test -p gluon-storage --release --test seq0_compaction`.

mod g1_util;
mod g2_util;
mod seq0_util;

use seq0_util::cases;

#[test]
fn s4_1_1_no_snapshot_compact_all_zeroes_everything() {
    for seed in seq0_util::seeds("GLUON_SEQ0_SEEDS", "GLUON_SEQ0_SEED", 4) {
        cases::no_snapshot_compact_all(seed);
    }
}

#[test]
fn s4_1_2_one_snapshot_held() {
    cases::one_snapshot_held();
}

#[test]
fn s4_1_3_not_the_bottom_zeroes_nothing() {
    cases::not_the_bottom();
}

#[test]
fn s4_1_4_flush_never_zeroes() {
    cases::flush_never_zeroes();
}

#[test]
fn s4_1_5_kept_tombstone_keeps_its_seq() {
    cases::kept_tombstone_keeps_its_seq();
}

#[test]
fn s4_1_6_i_range_then_newer_put_snapshot_above() {
    cases::range_i();
}

#[test]
fn s4_1_6_ii_snapshot_between_range_and_put() {
    cases::range_ii();
}

#[test]
fn s4_1_6_iii_snapshot_below_range_older_version_under_it() {
    cases::range_iii();
}

#[test]
fn s4_1_6_iv_newer_range_over_zeroed_keys() {
    cases::range_iv();
}

#[test]
fn s4_1_7_entry_cache_fills_a_zeroed_version_with_vseq_as_of() {
    cases::fill_of_a_zeroed_version();
}

#[test]
fn s4_1_8_seq_continuity_after_full_zeroing() {
    cases::seq_continuity();
}

#[test]
fn s4_1_9_f2_with_the_wal_deleted_on_a_zeroed_store() {
    cases::f2_on_a_zeroed_store();
}

#[test]
fn s4_1_10_repair_manifest_intact() {
    cases::repair_manifest_intact();
}

#[test]
fn s4_1_10_repair_manifest_lost() {
    cases::repair_manifest_lost();
}

#[test]
fn s4_1_10_repair_manifest_lost_with_a_leftover_wal_segment() {
    cases::repair_manifest_lost_with_leftover_wal();
}

#[test]
fn s4_1_10_repair_with_an_obsolete_bottom_input() {
    cases::repair_obsolete_bottom_input();
}

#[test]
fn s4_1_11_rdel_gc_over_zeroed_tables_keeps_and_drops_the_same() {
    cases::gc_interplay();
}

// ──────────────────── Review round 1 (R2 (i)) ────────────────────

/// Finding 1 (red): repair over a zeroed store, manifest intact, then the
/// WAL lost: each table's `max_seq` still bounds its original seqs and the
/// open passes F2.
#[test]
fn r1_f1_repair_keeps_the_original_bound_manifest_intact() {
    cases::repair_keeps_the_original_bound(false);
}

/// Finding 1 (red), the manifest-lost path (`rebuild_manifest`).
#[test]
fn r1_f1_repair_keeps_the_original_bound_manifest_rebuilt() {
    cases::repair_keeps_the_original_bound(true);
}

/// Finding 2 (a guard): a zeroed bottom compacted again into several
/// outputs, no newer write: each output's `max_seq` bounds its originals,
/// and F2 passes after the WAL is lost.
#[test]
fn r1_f2_recompaction_of_zeroed_inputs_keeps_the_bound() {
    cases::recompaction_keeps_the_zero_bound();
}

// ───────────────────────────── 4.1.12 ─────────────────────────────

/// 4.1.12: pages of `n` > 1 entries at `seq_w` 0.
mod pages {
    use crate::g1_util::*;
    use crate::g2_util::*;

    fn lean0() -> BuilderConfig {
        lean(cfg(0, 0, 75, 128, 2))
    }

    /// `n` unique 3-byte keys, every one at seq 0; values of 0 to 12
    /// bytes (runs at `C` = 0, an empty value inline).
    fn zeroed(n: usize) -> Model {
        let mut m = Model::default();
        let mut rng = SimRng::new(0x060_412 ^ n as u64);
        for i in 0..n {
            let k = format!("{i:03}");
            m.put(
                k.as_bytes(),
                0,
                Kind::Value,
                &value_bytes(&mut rng, (i * 5) % 13),
            );
        }
        m
    }

    /// 60 keys at seq 0, a third also with a held version above 2^32, one
    /// held tombstone and one key with two held versions.
    fn mixed() -> Model {
        let mut m = Model::default();
        let mut rng = SimRng::new(0x060_4122);
        let held = (1u64 << 32) + 77;
        for i in 0..60usize {
            let k = format!("mx{i:03}");
            if i % 3 == 0 {
                m.put(
                    k.as_bytes(),
                    held + i as u64,
                    Kind::Value,
                    &value_bytes(&mut rng, 9),
                );
            }
            if i == 9 {
                m.put(k.as_bytes(), held + 1_000, Kind::Tombstone, &[]);
                m.put(
                    k.as_bytes(),
                    held + 2_000,
                    Kind::Value,
                    &value_bytes(&mut rng, 4),
                );
            }
            m.put(
                k.as_bytes(),
                0,
                Kind::Value,
                &value_bytes(&mut rng, (i * 7) % 11),
            );
        }
        m
    }

    /// Builds `m` lean at every level; the first key page must hold every
    /// entry with `seq_w` = `want_w`; `parse_key_page` and the view at
    /// every level accept it and give the model's entries, in order.
    fn check(name: &str, m: &Model, want_w: usize) {
        let c = lean0();
        let want = oracle_region(m, &c, ID);
        let es = m.entries();
        assert_eq!(
            hdr(&want.pages[0]).n,
            es.len(),
            "test bug: {name}: the oracle's first key page does not hold every entry"
        );
        for k in levels() {
            let ctx = format!("{name}: level {}", k.level());
            let r = build_at(m, &c, ID, k, &ctx);
            assert_region_eq(&r, &want, &ctx);
            let pages = key_page_cases(&ctx, &r, &c);
            assert_eq!(pages.len(), 1, "{ctx}: key pages");
            let p = &pages[0];
            let h = hdr(&p.page);
            assert_eq!(h.n, es.len(), "{ctx}: entries on the page");
            assert_eq!(h.seq_w, want_w, "{ctx}: seq_w");
            if want_w == 0 {
                assert_eq!(h.seq_off, 0, "{ctx}: seq_off at seq_w 0");
            }
            let d = decoded(p);
            let got: Vec<(Vec<u8>, u64)> =
                d.entries().iter().map(|e| (e.key.clone(), e.seq)).collect();
            let model: Vec<(Vec<u8>, u64)> = es.iter().map(|e| (e.key.clone(), e.seq)).collect();
            assert_eq!(got, model, "{ctx}: parse_key_page's (key, seq) entries");
            for lv in levels() {
                validate_key_page(&p.page, p.page_no, &p.ctx, lv).unwrap_or_else(|e| {
                    panic!("{ctx}: validate_key_page at {} rejects it: {e}", lv.level())
                });
                let v = view_at(p, lv);
                assert_eq!(
                    v.len(),
                    d.entries().len(),
                    "{ctx}: view length at {}",
                    lv.level()
                );
                for (i, e) in d.entries().iter().enumerate() {
                    assert_eq!(&v.entry(i), e, "{ctx}: view at {}: entry {i}", lv.level());
                }
            }
        }
    }

    #[test]
    fn s4_1_12_pages_of_zeroed_entries_at_seq_w_0() {
        for n in [2usize, 16, 17, 256] {
            check(&format!("{n} zeroed entries"), &zeroed(n), 0);
        }
    }

    #[test]
    fn s4_1_12_page_mixing_zeroed_and_held_above_2_32() {
        check("zeroed and held", &mixed(), 8);
    }
}
