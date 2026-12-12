//! The named test bodies of slice 035's page-level canaries (acceptance 5).
//! `g2_search.rs` runs each as a `#[test]`; `g2_canary.rs` runs it with one
//! bug planted and requires it to fail.
//!
//! | Planted bug (`page::canary::Canary`) | Named test |
//! |---|---|
//! | `K2NoTieSearch` | [`k2_seek_equals_lower_bound`] |
//! | `K3StopAtGroupEnd` | [`k3_find_and_get_equal_linear_scan`] |

use super::*;
use crate::g1_util::*;

/// Every key page of the search corpus at seed `seed`.
pub fn search_pages(seed: u64) -> Vec<(KeyPageCase, Vec<Vec<u8>>)> {
    let mut out = Vec::new();
    for (name, m, c) in search_corpus(seed) {
        let ctx = format!("seed {seed} {name}");
        let r = build(&m, &c, &ctx);
        let keys: Vec<Vec<u8>> = m.0.keys().cloned().collect();
        for kp in key_page_cases(&ctx, &r, &c) {
            out.push((kp, keys.clone()));
        }
    }
    out
}

/// K2 (acceptance 4): at every level, `seek` on every key page of the
/// search corpus equals the oracle's lower bound for keys present, absent,
/// before the first and after the last, inside tie runs and `SAME_KEY`
/// runs, on `CONT_PREV` and `CONT_NEXT` pages, at `tie_min_fill` 0, 75 and
/// 100.
pub fn k2_seek_equals_lower_bound() {
    for seed in g2_seeds(1) {
        let mut rng = SimRng::new(seed ^ 0x6202);
        for (kp, keys) in search_pages(seed) {
            let es = decoded(&kp).entries().to_vec();
            let ps = probes(&es, &keys, &mut rng);
            for k in levels() {
                let v = view_at(&kp, k);
                for p in &ps {
                    let want = o_seek(&es, p);
                    let got = no_panic(|| v.seek(p)).unwrap_or_else(|e| {
                        panic!("{}: level {}: seek panicked: {e}", kp.name, k.level())
                    });
                    assert_eq!(
                        got,
                        want,
                        "{}: level {}: seek({:02x?}) (n = {})",
                        kp.name,
                        k.level(),
                        &p[..p.len().min(40)],
                        es.len()
                    );
                }
            }
        }
    }
}

/// K3 (acceptance 4): at every level, `find` and `get` on every key page of
/// the search corpus equal a linear scan of G1's decoded entries: present
/// and absent keys, every version's seq, one below it, 0 and `MAX_SEQ`,
/// tie runs that cross groups, `SAME_KEY` runs and `CONT` pages.
pub fn k3_find_and_get_equal_linear_scan() {
    for seed in g2_seeds(1) {
        let mut rng = SimRng::new(seed ^ 0x6203);
        for (kp, keys) in search_pages(seed) {
            let es = decoded(&kp).entries().to_vec();
            let ps = probes(&es, &keys, &mut rng);
            for k in levels() {
                let v = view_at(&kp, k);
                for p in &ps {
                    let ctx = || {
                        format!(
                            "{}: level {}: key {:02x?}",
                            kp.name,
                            k.level(),
                            &p[..p.len().min(40)]
                        )
                    };
                    let got = no_panic(|| v.find(p))
                        .unwrap_or_else(|e| panic!("{}: find panicked: {e}", ctx()));
                    assert_eq!(got, o_find(&es, p), "{}: find", ctx());
                    let mut snaps = vec![0, 1, MAX_SEQ];
                    for e in es.iter().filter(|e| e.key == *p) {
                        snaps.extend([e.seq, e.seq - 1, e.seq + 1]);
                    }
                    for s in snaps {
                        let got = no_panic(|| v.get(p, s))
                            .unwrap_or_else(|e| panic!("{}: get panicked: {e}", ctx()));
                        assert_eq!(got, o_get(&es, p, s), "{}: get at {s}", ctx());
                    }
                }
            }
        }
    }
}
