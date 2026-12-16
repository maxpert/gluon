//! Slice 045, acceptance 3 (**verification still catches every
//! corruption**, through the frame path).
//!
//! - **Key page, every region**
//!   ([`every_region_of_a_bad_key_page_read_alone_fails_and_its_frame_is_recycled`]):
//!   one flipped bit in each region of a key page read alone (trailer,
//!   header, hints, groups, tags, sections, key heap, value heap; then
//!   resealed flips of every entry's tag, a hint and `n`): the `get` is
//!   `Corruption`, nothing is admitted, the page is not resident; a repeat
//!   `get` of the bad page fails again, read into the same (recycled)
//!   frame; the next `get` of a good page is read into that frame,
//!   returns the model's value and is admitted in it.
//! - **Run page** ([`a_bad_one_page_run_cluster_fails_and_its_frame_is_recycled`]):
//!   the same for a run page read alone as a one-page cluster.
//! - **Canary target** ([`named::a_bad_key_page_read_alone_is_never_resident`]).
//! - **Engine, full cache** ([`engine_a_bad_key_page_on_a_full_cache_fails_and_admits_nothing`]):
//!   `Db::get` of a bad key page on a full 16-page cache (spares from
//!   eviction): `Corruption` twice, the cache unchanged, then good keys
//!   still read right through the recycled frames.
//!
//! The recycled-frame rule (Contents 1 and 2): a frame that fails
//! verification goes back to the thread as its spare, and the thread's
//! next single-page read uses a spare rather than a new frame; each case
//! runs on a fresh thread, so that frame is the thread's only spare.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod g5_util;
mod getcpu_util;

use std::sync::Arc;

use gluon_storage::key::MAX_SEQ;
use gluon_storage::table2::{Found, PAGE_SIZE, Table2};
use gluon_storage::{Db, Error};

use g3d_util::PageClass2;
use g4_util::{PAGE_COST, Region, Store, all_inline, assert_charge};
use g5_util::{
    Fixture, G5Cache, inline_only, is_run, keys_where, needed_pages, run_pages_of, show, small_runs,
};
use getcpu_util::named::check_answer;
use getcpu_util::*;

type Res = gluon_storage::Result<Option<Found>>;

/// A `get`'s result, value, reads and admitted pages.
type Outcome = (Res, Vec<u8>, Vec<AddrRead>, Vec<(u32, PageClass2)>);

/// One `get_value_gap`: its result, the value, the reads with their
/// destinations, and what was admitted.
fn get(t: &Table2, addr: &AddrFs, cache: &mut G5Cache, key: &[u8], g: u8) -> Outcome {
    addr.take();
    cache.clear_log();
    let mut out = Vec::new();
    let r = t.get_value_gap(key, MAX_SEQ, cache, &mut out, g);
    (
        r,
        out,
        addr.take(),
        cache.inserts.iter().map(|&(p, c, _)| (p, c)).collect(),
    )
}

fn is_corruption(r: &Res) -> bool {
    matches!(r, Err(Error::Corruption(_)))
}

/// The bad-page sequence on a fresh thread: `bad_key` (whose lookup reads
/// the bad page `bad` alone, after `before` reads) fails twice, admitting
/// nothing but what the intact pages before it admit; then `good_key`
/// (whose first read is of an intact page, read alone) returns the model's
/// value through the bad read's frame.
#[allow(clippy::too_many_arguments)]
fn bad_then_good(
    fx: &Fixture,
    bad: (u32, PageClass2),
    bad_key: &[u8],
    good_key: &[u8],
    good_page: u32,
    g: u8,
    before: usize,
    ctx: &str,
) {
    on_fresh_thread(|| {
        let (t, addr) = open_addr(fx);
        let mut cache = G5Cache::new();
        let mut bad_dest = None;
        for pass in 0..2 {
            let ctx = format!("{ctx}: get {} (pass {pass})", show(bad_key));
            let (r, _, reads, inserted) = get(&t, &addr, &mut cache, bad_key, g);
            assert!(
                is_corruption(&r),
                "{ctx}: want Corruption, got {:?}",
                r.as_ref().map(|f| f.map(|f| f.seq))
            );
            let pages: Vec<(u32, u64)> = reads.iter().map(AddrRead::pages).collect();
            let want_last = (bad.0, 1u64);
            assert_eq!(
                pages.last(),
                Some(&want_last),
                "{ctx}: test bug: the bad page is not read alone last: {pages:?}"
            );
            if pass == 0 {
                assert_eq!(pages.len(), before + 1, "{ctx}: test bug: reads {pages:?}");
            }
            assert!(
                !inserted.contains(&bad),
                "{ctx}: the bad page {bad:?} was admitted ({inserted:?})"
            );
            assert!(
                !cache.holds(bad.0, bad.1),
                "{ctx}: the bad page {bad:?} is resident"
            );
            let d = reads.last().unwrap().dest;
            if let Some(d0) = bad_dest {
                assert_eq!(
                    d, d0,
                    "{ctx}: the repeat read of the bad page went to {d:#x}, not to the \
                     recycled frame {d0:#x}"
                );
            }
            bad_dest = Some(d);
            assert_resident_is_the_file(&mut cache, fx, true, &ctx);
        }
        let d0 = bad_dest.unwrap();
        // The next get of a good page, through the recycled frame.
        let ctx = format!("{ctx}: then get {} (page {good_page})", show(good_key));
        let (r, out, reads, _) = get(&t, &addr, &mut cache, good_key, g);
        check_answer(fx, good_key, r, &out, &ctx);
        let first = reads
            .first()
            .copied()
            .unwrap_or_else(|| panic!("{ctx}: no read"));
        assert_eq!(
            first.pages(),
            (good_page, 1),
            "{ctx}: test bug: reads {reads:?}"
        );
        assert_eq!(
            first.dest, d0,
            "{ctx}: the good page was read into {:#x}, not into the recycled frame {d0:#x}",
            first.dest
        );
        let kp = resident_page(&mut cache, fx.id.object_id, good_page, PageClass2::Key)
            .unwrap_or_else(|| panic!("{ctx}: the good key page is not resident"));
        assert_eq!(
            addr_of(&kp),
            d0,
            "{ctx}: the good page was not admitted in the frame it was read into"
        );
        assert_resident_is_the_file(&mut cache, fx, true, &ctx);
        // The bad page still fails; the good one still reads.
        let (r, _, _, _) = get(&t, &addr, &mut cache, bad_key, g);
        assert!(is_corruption(&r), "{ctx}: the bad page read again: {r:?}");
        assert!(
            !cache.holds(bad.0, bad.1),
            "{ctx}: the bad page is resident"
        );
        let (r, out, _, _) = get(&t, &addr, &mut cache, good_key, g);
        check_answer(fx, good_key, r, &out, &ctx);
    });
}

#[test]
fn every_region_of_a_bad_key_page_read_alone_fails_and_its_frame_is_recycled() {
    let base = inline_only();
    let groups = base.geo.groups();
    let mut cases = 0;
    for o in [1, groups / 2, groups - 2] {
        let p = base.geo.page[o as usize];
        assert_reseal_is_identity(&base, p);
        let page = &base.bytes[p as usize * PAGE_SIZE..(p as usize + 1) * PAGE_SIZE];
        let bad_key = base.keys_of(o)[0].clone();
        let o2 = if o + 3 < groups { o + 3 } else { o - 3 };
        let good_page = base.geo.page[o2 as usize];
        let good_key = base.keys_of(o2).last().unwrap().clone();
        for flip in key_page_flips(page) {
            let fx = flipped(&base, p, &flip);
            for g in [0u8, 1] {
                let ctx = format!("{}: group {o}, gap {g}", fx.name);
                bad_then_good(
                    &fx,
                    (p, PageClass2::Key),
                    &bad_key,
                    &good_key,
                    good_page,
                    g,
                    0,
                    &ctx,
                );
                cases += 1;
            }
        }
    }
    assert!(cases >= 60, "test bug: {cases} cases");
}

#[test]
fn a_bad_one_page_run_cluster_fails_and_its_frame_is_recycled() {
    // R = 2 at gap 0: the key page is read alone (and admitted when it
    // verifies), then the value's one run page alone.
    let base = small_runs(2);
    let cands: Vec<(u32, Vec<u8>)> = keys_where(&base, |f| is_run(f) && run_pages_of(f) == 1)
        .into_iter()
        .filter(|(o, _)| base.geo.len[*o as usize] - 1 == 2)
        .collect();
    assert!(cands.len() >= 6, "test bug");
    let mut cases = 0;
    let picks = [0, cands.len() / 2, cands.len() - 1];
    for (n, &i) in picks.iter().enumerate() {
        let (o, k) = &cands[i];
        let f = base.locate(k, MAX_SEQ).found.unwrap();
        let q = needed_pages(&f)[0];
        // A group whose key page is also read alone at gap 0 (run 2).
        let o2 = cands[picks[(n + 1) % 3]].0;
        assert_ne!(*o, o2, "test bug");
        let good_page = base.geo.page[o2 as usize];
        let good_key = base.keys_of(o2)[0].clone();
        for flip in run_page_flips() {
            let fx = flipped(&base, q, &flip);
            let ctx = format!("{}: group {o}, gap 0", fx.name);
            bad_then_good(
                &fx,
                (q, PageClass2::Run),
                k,
                &good_key,
                good_page,
                0,
                1,
                &ctx,
            );
            cases += 1;
        }
    }
    assert_eq!(cases, 9, "test bug");
}

#[test]
fn a_bad_key_page_read_alone_is_never_resident() {
    getcpu_util::named::a_bad_key_page_read_alone_is_never_resident();
}

// ---------------------------------------------------------------------------
// Engine level

/// `s`'s store with byte `at` of its table XORed with `mask`, on a copy
/// of its file system, opened with a cache of `cache` bytes.
fn flipped_db(s: &Store, at: u64, mask: u8, cache: u64, ctx: &str) -> Db {
    use gluon_storage::fs::Fs;
    let sim = s.sim.fork();
    let path = g3c_util::table_path(s.live.meta.number);
    let mut b = sim.read_all(&path).unwrap();
    b[at as usize] ^= mask;
    sim.remove(&path).unwrap();
    let mut f = sim.create(&path).unwrap();
    f.append(&b).unwrap();
    f.sync().unwrap();
    sim.sync_dir(g3c_util::dir()).unwrap();
    let db = Db::open(Arc::new(sim), g3c_util::dir(), g4_util::read_opts(cache))
        .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    db.check_table_cache()
        .unwrap_or_else(|e| panic!("{ctx}: load: {e}"));
    db
}

#[test]
fn engine_a_bad_key_page_on_a_full_cache_fails_and_admits_nothing() {
    let s = Store::build(
        "getcpu engine corruption",
        &[Region::new("a", 3_000, all_inline)],
    );
    let groups = s.geo.groups();
    assert!(groups >= 40, "test bug: {groups} groups");
    let cache = 16 * PAGE_COST;
    let mut cases = 0;
    for (o, at) in [
        (groups / 2, 2_000u64),
        (groups / 3, 0x04),
        (groups - 2, 4_095),
    ] {
        let p = s.key_page(o);
        let ctx = format!("engine: key page {p} (group {o}) byte {at} bad");
        let db = flipped_db(&s, u64::from(p) * PS + at, 0x08, cache, &ctx);
        // Fill the cache with other groups' key pages (cold reads).
        let others: Vec<u32> = (0..groups).filter(|&x| x.abs_diff(o) > 2).collect();
        for (i, &x) in others.iter().enumerate().take(40) {
            let k = &s.keys_of(x)[0];
            let got = db.get(k).unwrap_or_else(|e| panic!("{ctx}: fill {i}: {e}"));
            assert!(
                got.as_ref() == s.model.get(k),
                "{ctx}: fill {i}: a wrong value"
            );
        }
        let entries = db.cache_entries();
        let usage = db.cache_usage();
        // Slice 055 (ruling 8.3): the ghost's keys are charged against the
        // shard, so a full cache holds its capacity less the ghost's
        // charge, in whole pages.
        let pages = db.page_cache().expect("a block cache");
        assert_eq!(pages.shards(), 1, "{ctx}: test bug: more than one shard");
        assert_eq!(
            pages.shard_capacity(),
            cache,
            "{ctx}: test bug: shard capacity"
        );
        let ghost = pages.s3fifo_stats(0).ghost_bytes;
        assert!(
            ghost <= cache,
            "{ctx}: the ghost is charged {ghost} B of {cache} B"
        );
        let want = (cache - ghost) / PAGE_COST;
        assert!(
            want > 8,
            "{ctx}: test bug: the ghost ({ghost} B) leaves room for {want} of 16 pages"
        );
        assert_eq!(
            entries, want,
            "{ctx}: test bug: the cache is not full: {want} pages of {PAGE_COST} B fit in \
             {cache} B beside a ghost charged {ghost} B"
        );
        let bad = &s.keys_of(o)[0];
        for pass in 0..2 {
            match db.get(bad) {
                Err(Error::Corruption(_)) => {}
                other => panic!(
                    "{ctx}: get {} (pass {pass}): want Corruption, got {:?}",
                    show(bad),
                    other.map(|v| v.map(|v| v.len()))
                ),
            }
            assert_eq!(
                db.cache_entries(),
                entries,
                "{ctx}: pass {pass}: entries changed"
            );
            assert_eq!(
                db.cache_usage(),
                usage,
                "{ctx}: pass {pass}: the charge changed"
            );
        }
        // Good keys still read right, through recycled frames.
        for (i, &x) in others.iter().enumerate().skip(40).take(40) {
            for k in s.keys_of(x).iter().step_by(7) {
                let got = db
                    .get(k)
                    .unwrap_or_else(|e| panic!("{ctx}: after, {i}: {e}"));
                assert!(
                    got.as_ref() == s.model.get(k),
                    "{ctx}: after the bad page, get {}: a wrong value",
                    show(k)
                );
            }
        }
        assert_charge(&db, cache, &ctx);
        db.close().unwrap();
        cases += 1;
    }
    assert_eq!(cases, 3);
}
