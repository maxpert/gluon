//! The bodies of the interleaved-table read tests that
//! `tests/ilv_read_canary.rs` also runs with a bug planted (cfg
//! `gluon_canary`). Each is one test of `tests/ilv_read_*.rs` or
//! `tests/ilv_scan_*.rs`.

use gluon_storage::cache::Priority;
use gluon_storage::table2::Table2;

use super::*;

/// A cold get of an inline key whose tag is shared with an out-of-line
/// value of its key page (the collision group, K5 at page 18) reads the
/// record's range `[17, 20)`, in which value pages 17 and 19 are
/// read-through: neither admitted nor hashed. Only the key page is
/// admitted.
pub fn read_through() {
    let what = "read-through (a tag collision)";
    let fx = fx_get();
    let (_, _, b) = collision_group();
    let key = get_key(5, b);
    let plan = fx.plan(&key, 8, false);
    assert_eq!(
        plan,
        (5, Plan::Range(17, 20)),
        "{what}: fixture: the colliding pair's range"
    );
    assert!(
        fx.value_pages_of(&key).is_empty() && fx.model.contains_key(&key),
        "{what}: fixture: the key's value is inline"
    );
    let (db, log) = fx.open(|_| {});
    trace_start(&db);
    let h0 = hashes();
    let reads = fx.cold_get(&db, &log, &key, what);
    let h = hashes() - h0;
    let ins = inserts(&db, fx.cache_id());
    fx.assert_reads(&key, plan, &reads, what);
    assert!(
        ins.iter().all(|&(p, c, _)| (p, c) == (18, 0)) && !ins.is_empty(),
        "{what}: only key page 18 is admitted (read-through pages 17 and 19 are not): {ins:?}"
    );
    assert_eq!(
        h, 0,
        "{what}: no value page is hashed (the key's value is inline; pages 17 and 19 are \
         read-through)"
    );
}

/// A get map that is well formed but names the wrong pages costs reads,
/// never answers. K4's record has its two tags swapped (it still passes
/// verify rules M1 to M6). So e09's cold get reads `[6, 8)` first (the
/// record now says "wholly in the carried page"), and e00's reads key
/// page 7 alone first (the record now says "through own page 10", 11
/// pages, above the limit of 8). Every key of the store still answers the
/// model.
pub fn wrong_map() {
    let what = "wrong but valid map";
    let fx = fx_get();
    let (e00, e09) = (gkey(4, 0), gkey(4, 9));
    let (t0, t9) = (tag_of(&e00), tag_of(&e09));
    assert_eq!(
        fx.recs[4],
        Rec::Listed {
            d: 1,
            pairs: vec![(t0, 0x80), (t9, 10)]
        },
        "{what}: fixture: K4's record"
    );
    let wrong = Rec::Listed {
        d: 1,
        pairs: vec![(t9, 0x80), (t0, 10)],
    };
    let (_, k, at) = map_records(&fx.t, fx.read())[4].clone();
    let map_page = (fx.read().map_first + k) as usize;
    edit_table(&fx.fs, |pages, seed| {
        let b = &mut pages[map_page];
        let bytes = encode_rec(&wrong);
        b[at..at + bytes.len()].copy_from_slice(&bytes);
        reseal(b, seed);
    });
    let (db, log) = fx.open(|_| {});
    for k in fx.model.keys() {
        fx.cold_get(&db, &log, k, what);
    }
    let r9 = fx.cold_get(&db, &log, &e09, what);
    assert_eq!(
        r9.first(),
        Some(&(6, 2)),
        "{what}: e09's first read follows the (wrong) record: [6, 8); reads {r9:?}"
    );
    let r0 = fx.cold_get(&db, &log, &e00, what);
    assert_eq!(
        r0.first(),
        Some(&(7, 1)),
        "{what}: e00's first read follows the (wrong) record: key page 7 alone; reads {r0:?}"
    );
}

/// An uncached forward scan of the uniform fixture (30 groups) hashes
/// each value page once per read buffer it is lent from: the sum, over
/// the group-region reads, of the value pages each read moved. A shared
/// page is hashed once in a buffer (the scan remembers its hash), and
/// again after a buffer replacement (a remembered hash is never used for
/// bytes it was not computed from).
pub fn uncached_rehash() {
    let what = "uncached forward scan";
    let fx = fx_uniform(30, false);
    let (db, log) = fx.open(|o| o.block_cache_bytes = 0);
    let h0 = hashes();
    let got = scan_fwd(&db, None).unwrap_or_else(|e| panic!("{what}: scan: {e}"));
    let h = hashes() - h0;
    assert!(
        got == model_from(&fx.model, None),
        "{what}: the scan returns the model ({} pairs)",
        got.len()
    );
    let reads = fx.group_reads(&log.take());
    let want: u64 = reads.iter().map(|&r| fx.value_pages_in(r)).sum();
    assert_eq!(
        h,
        want,
        "{what}: value-page hashes: each value page once per read that moved it ({} reads: \
         {reads:?}); {} value pages in the table",
        reads.len(),
        fx.value_pages().len()
    );
}

/// Key pages that share a value page must agree on its hash (verify rule
/// I8), and a scan checks it: the boundary fixture with K2's `rhash[0]`
/// (page 2, which K0, K2, K3 and K4 cover) changed and K2 resealed: a
/// direct (uncached) table scan, forward and in reverse, holds the four
/// groups in one buffer, so K2's entry is compared with the remembered
/// hash of page 2; the scan fails with `Corruption` and lends no wrong
/// value.
pub fn disagreement() {
    let what = "K2 disagrees on page 2's hash";
    let (fs, model) = boundary_store();
    edit_table(&fs, |pages, seed| {
        let b = &mut pages[4];
        let at = usize::from(u16::from_le_bytes([b[0x2E], b[0x2F]]));
        b[at] ^= 0x01;
        reseal(b, seed);
    });
    let t = verify_util::sim_tables(&fs).remove(0);
    let tab = Table2::open(&verify_util::arc(&fs), &t.path, t.pages(), t.identity())
        .unwrap_or_else(|e| panic!("{what}: open the table: {e}"));
    for reverse in [false, true] {
        let dir = if reverse { "reverse" } else { "forward" };
        let mut it = tab.iter();
        if reverse {
            it.seek_to_last()
                .unwrap_or_else(|e| panic!("{what}: seek_to_last: {e}"));
        }
        let mut n = 0;
        let r = loop {
            let step = if reverse { it.prev() } else { it.next() };
            match step {
                Ok(Some(e)) => {
                    assert_eq!(
                        model.get(e.key).map(Vec::as_slice),
                        Some(e.value),
                        "{what}: {dir}: entry {} lent a wrong value",
                        show(e.key)
                    );
                    n += 1;
                }
                Ok(None) => break Ok(n),
                Err(e) => break Err(e),
            }
        };
        assert!(
            matches!(r, Err(Error::Corruption(_))),
            "{what}: {dir}: the scan must be Corruption, got {r:?}"
        );
    }
}

/// A scan that finds its key page cached reads only the value pages it
/// needs, and fills a missing page (a hole) when it reaches it: the holes
/// fixture with tombstones at K1's e02-e04, K1's key page cached (a get
/// of e00): `Db::scan(e02, None, 2)` needs e02-e04 (its 2 + 1), all
/// tombstones, so it reads nothing at first; it then runs past its hint
/// to e05, whose pages 4 and 5 are holes: each is read on its own (one
/// page), hashed and admitted `Low`; the scan returns the model's e05 and
/// e06. Pages 2 and 6 are not read.
pub fn holes_past_hint() {
    let what = "holes past the hint";
    let fx = fx_holes(true);
    let (db, log) = fx.open(|_| {});
    fx.cold_get(&db, &log, &gkey(1, 0), what);
    log.clear();
    trace_start(&db);
    let h0 = hashes();
    let got = db
        .scan(&gkey(1, 2), None, 2)
        .unwrap_or_else(|e| panic!("{what}: scan: {e}"));
    let h = hashes() - h0;
    let ins = inserts(&db, fx.cache_id());
    let reads = fx.group_reads(&log.take());
    let want: Vec<(Vec<u8>, Vec<u8>)> = model_from(&fx.model, Some(&gkey(1, 2)))
        .into_iter()
        .take(2)
        .collect();
    assert!(
        got == want,
        "{what}: the scan returns the model's e05 and e06: got {:?}",
        got.iter().map(|p| show(&p.0)).collect::<Vec<_>>()
    );
    assert_eq!(
        reads,
        vec![(4, 1), (5, 1)],
        "{what}: nothing read for the hinted entries, then holes 4 and 5 one page each"
    );
    let runs: Vec<(u32, Priority)> = ins
        .iter()
        .filter(|i| i.1 == 1)
        .map(|i| (i.0, i.2))
        .collect();
    assert_eq!(
        runs,
        vec![(4, Priority::Low), (5, Priority::Low)],
        "{what}: the filled holes are admitted Low (inserts {ins:?})"
    );
    assert_eq!(h, 2, "{what}: each filled hole is hashed once");
}

/// The mirror of [`uncached_rehash`]. An uncached reverse scan of the
/// uniform fixture (30 groups) from the last key hashes each value page
/// once per read buffer it is lent from: the sum, over the group-region
/// reads, of the value pages each read moved. Stepping back from a group
/// to the one before it, the earlier group's last page is the later
/// group's first, so its hash is remembered; when the later group came
/// from the previous reverse read, that page was checked in another
/// buffer, so it is hashed again (the generation counts every replacement
/// of the span buffer).
pub fn uncached_rehash_rev() {
    let what = "uncached reverse scan";
    let fx = fx_uniform(30, false);
    let (db, log) = fx.open(|o| o.block_cache_bytes = 0);
    let h0 = hashes();
    let got = scan_rev(&db, None).unwrap_or_else(|e| panic!("{what}: scan: {e}"));
    let h = hashes() - h0;
    assert!(
        got == model_back(&fx.model, None),
        "{what}: the reverse scan returns the model ({} pairs)",
        got.len()
    );
    let reads = fx.group_reads(&log.take());
    assert!(
        reads.len() > 1,
        "{what}: fixture: several reverse reads, so a memo crosses a buffer replacement: \
         {reads:?}"
    );
    let want: u64 = reads.iter().map(|&r| fx.value_pages_in(r)).sum();
    assert_eq!(
        h,
        want,
        "{what}: value-page hashes: each value page once per read that moved it ({} reads: \
         {reads:?}); {} value pages in the table",
        reads.len(),
        fx.value_pages().len()
    );
}
