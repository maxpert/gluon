//! Slice 048b, acceptance §4.4: the **table level** in reverse (R4,
//! `the design notes`): `Table2Iter::prev`,
//! `seek_for_prev` and `seek_to_last`.
//!
//! - **Oracle.** `prev` over a whole table equals `next` reversed, entry
//!   for entry (key, seq, kind, value), through a cache (an unbounded one,
//!   and a FIFO of 8 pages so hits and misses mix and the reads take
//!   every size of the adaptive rule) and direct, over tables whose
//!   groups are one key page and tables with runs, at `C` = 0 and `C` =
//!   512 (inline, run, large values; tombstones; versions), at every SIMD
//!   level. `seek_for_prev(k)` then `prev` equals the forward entries
//!   `<= k` reversed, for keys present, absent, before all, past all and
//!   `FF` runs.
//! - **Read counts** (counting `Fs`, cold cache), by the rule of
//!   `rev_util/table.rs` (slice 041 mirrored): reads of 1, 2, 4, ...
//!   groups up to 64 pages at strictly descending offsets, each an
//!   ascending block ending at the group needed; the total equals the
//!   forward walk's; every group verified and inserted once.
//!   `seek_for_prev` to a group's last key reads that group alone and no
//!   later one; to a key whose versions continue past its first group,
//!   it reads the group they end in too, and nothing after it.
//! - **Hostile** (checksum-valid forged pages, `g3a_hostile`'s
//!   constructions), each `Corruption` when reached in reverse, never a
//!   wrong entry or a panic: a `CONT_NEXT` cleared (ruling 2(c)); a
//!   `CONT_PREV` cleared; `CONT_NEXT`/`CONT_PREV` set across two pages
//!   whose keys differ (out of order across the pages by `order_across`);
//!   two adjacent groups swapped (out of order, and each page's last entry
//!   no longer its level 0 separator); two key pages of one level 0 page
//!   swapped (ruling 2(a): the separator check alone).
//!   Review ruling 1: a key page whose first entry is replaced by an
//!   earlier key of the group before (restamped and resealed, so it still
//!   agrees with its own level 0 separator, `run` and `front`): only the
//!   full-table `order_across` check of the reverse step catches it.
//! - **After an error** (review ruling 3): once a reverse call returned an
//!   error, no later `prev` returns an entry (`Ok(None)` or an error), as
//!   a forward `next` after an error returns none (048a: "an error ends
//!   the iteration"; the forward control is in the same test).
//! - **Bit flips.** A flipped bit (no reseal) in a key page or a run page
//!   of a group the reverse walk reaches is `Corruption`, and no page of
//!   that group is cached; the same flip in a group beyond where the
//!   reverse walk stops gives no error.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rev_table`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3d_util;
#[path = "rev_util/table.rs"]
mod rev_table_util;

use g3a_util::*;
use g3d_util::{CountCache, Geometry, PageClass2, group_reads};
use rev_table_util::*;

// ───────────────────────────── oracle ─────────────────────────────

/// Inline values only (`C` = 2,048, values under 100 bytes): every group
/// is one key page; some keys have versions and tombstones.
fn inline_model(seed: u64) -> Model {
    let mut rng = SimRng::new(seed ^ 0x048B_7AB1);
    let mut m = Model::default();
    let mut seq = 1;
    for k in 0..1500u32 {
        let versions = if rng.chance(1, 10) {
            2 + rng.below(4)
        } else {
            1
        };
        for _ in 0..versions {
            seq += 1;
            if rng.chance(1, 12) {
                m.put(format!("inl/{k:06}").as_bytes(), seq, Kind::Tombstone, &[]);
            } else {
                let len = rng.below(100) as usize;
                m.put(
                    format!("inl/{k:06}").as_bytes(),
                    seq,
                    Kind::Value,
                    &value_bytes(&mut rng, len),
                );
            }
        }
    }
    m
}

/// Keys near the model's: each with a byte appended, its last byte less
/// one, and absent extremes (`FF` runs, the empty key).
fn probes(m: &Model, rng: &mut SimRng, n: usize) -> Vec<Vec<u8>> {
    let keys: Vec<&Vec<u8>> = m.0.keys().collect();
    let mut out = vec![
        Vec::new(),
        vec![0x00],
        vec![0xFF],
        vec![0xFF; 16],
        vec![0xFF; 1024],
        keys[0].clone(),
        keys[keys.len() - 1].clone(),
    ];
    for _ in 0..n {
        let k = keys[rng.below(keys.len() as u64) as usize];
        out.push(k.clone());
        let mut a = k.clone();
        a.push(rng.next_u64() as u8);
        out.push(a);
        if let Some(&last) = k.last() {
            let mut b = k.clone();
            *b.last_mut().unwrap() = last.wrapping_sub(1);
            out.push(b);
        }
    }
    out.retain(|k| k.len() <= 1024);
    out
}

fn check_oracle(name: &str, m: &Model, o: &Table2Options) {
    let want: Vec<Got> = m.entries().iter().map(own_model).collect();
    let mut rev_want = want.clone();
    rev_want.reverse();
    let mut rng = SimRng::new(0x048B_0A0A);
    let ps = probes(m, &mut rng, 24);
    for k in levels() {
        let ctx = format!("{name}: level {}", k.level());
        let f = open_model(&ctx, m, o, k);
        // Whole table: cached (unbounded, and a FIFO of 8 pages), direct.
        let mut big = PageCache::new();
        let mut fifo = CountCache::fifo(8);
        let walks: [(&str, Result<Vec<Got>, Error>); 3] = [
            ("cached", reverse_all(&mut f.t.iter_cached(&mut big))),
            (
                "cached, 8-page FIFO",
                reverse_all(&mut f.t.iter_cached(&mut fifo)),
            ),
            ("direct", reverse_all(&mut f.t.iter())),
        ];
        for (how, got) in walks {
            let got = got.unwrap_or_else(|e| panic!("{ctx}, {how}: reverse walk: {e}"));
            assert_eq!(got.len(), rev_want.len(), "{ctx}, {how}: entries");
            if let Some(i) = (0..got.len()).find(|&i| got[i] != rev_want[i]) {
                panic!(
                    "{ctx}, {how}: reverse entry {i} is {:?}@{}, want {:?}@{}",
                    got[i].0.escape_ascii().to_string(),
                    got[i].1,
                    rev_want[i].0.escape_ascii().to_string(),
                    rev_want[i].1
                );
            }
        }
        // A second cached walk over the warm cache: the same.
        let got = reverse_all(&mut f.t.iter_cached(&mut big)).unwrap();
        assert!(got == rev_want, "{ctx}: a warm cached reverse walk differs");
        // seek_for_prev then prev, from fresh iterators and one reused.
        // One iterator through the 8-page FIFO, reused across the probes.
        let mut it = f.t.iter_cached(&mut fifo);
        for p in &ps {
            let le: Vec<&Got> = want.iter().filter(|e| e.0 <= *p).rev().take(40).collect();
            it.seek_for_prev(p)
                .unwrap_or_else(|e| panic!("{ctx}: seek_for_prev: {e}"));
            for (i, w) in le.iter().enumerate() {
                let e = it
                    .prev()
                    .unwrap_or_else(|e| panic!("{ctx}: prev: {e}"))
                    .map(|e| own_entry(&e));
                assert!(
                    e.as_ref() == Some(*w),
                    "{ctx}: seek_for_prev {:?}, entry {i}: {:?}, want {:?}@{}",
                    p.escape_ascii().to_string(),
                    e.map(|e| (e.0.escape_ascii().to_string(), e.1)),
                    w.0.escape_ascii().to_string(),
                    w.1
                );
            }
            if le.len() < 40 {
                assert!(
                    it.prev().unwrap().is_none(),
                    "{ctx}: seek_for_prev {:?}: an entry past the start",
                    p.escape_ascii().to_string()
                );
            }
            let mut direct = f.t.iter();
            direct.seek_for_prev(p).unwrap();
            let first = direct.prev().unwrap().map(|e| own_entry(&e));
            assert!(
                first.as_ref() == le.first().copied(),
                "{ctx}, direct: seek_for_prev {:?}: {:?}",
                p.escape_ascii().to_string(),
                first.map(|e| (e.0.escape_ascii().to_string(), e.1))
            );
        }
    }
}

#[test]
fn prev_equals_next_reversed_one_page_groups() {
    for seed in g3a_seeds(2) {
        let m = inline_model(seed);
        let o = topts_co(2048, 0);
        check_oracle(&format!("seed {seed}, one-page groups (C 2048)"), &m, &o);
    }
}

#[test]
fn prev_equals_next_reversed_with_runs_at_c0_and_c512() {
    for seed in g3a_seeds(2) {
        for c in [0usize, 512] {
            let m = random_model(0x048B_0000 + seed, Shape::TenantEntityId, 400, c, 0, true);
            check_oracle(
                &format!("seed {seed}, runs and large values (C {c})"),
                &m,
                &topts_co(c, 0),
            );
        }
    }
}

#[test]
fn prev_equals_next_reversed_with_versions_across_pages() {
    let (m, _) = base_versions();
    check_oracle(
        "versions across key pages (C 2048)",
        &m,
        &topts_co(2048, 2048),
    );
    check_oracle("versions across key pages (C 0)", &m, &topts_co(0, 0));
}

// ───────────────────────────── read counts ─────────────────────────────

#[test]
fn a_reverse_full_walk_reads_doubling_spans_ending_at_the_needed_group() {
    reverse_reads_end_at_the_needed_group();
}

/// `seek_for_prev` to a group's last key, where the next group starts
/// with another key: the first `prev` returns that entry and the reads
/// hold that group alone (the first read after a seek is one group) and
/// no later one; only its pages are inserted.
#[test]
fn seek_for_prev_to_a_groups_last_key_reads_no_later_group() {
    for (name, m) in [("e-inline", e_inline()), ("e-runs", e_runs())] {
        let f = open_model(name, &m, &topts_co(512, 0), scalar());
        let n = f.geo.groups();
        for g in [0, 1, n / 3, n / 2, n - 2, n - 1] {
            let (key, seq) = f.geo.last[g as usize].clone();
            if g + 1 < n {
                assert_ne!(
                    f.geo.last[g as usize].0,
                    f.want[first_entry(&f, g + 1)].key,
                    "test bug: a key across groups"
                );
            }
            let mut cache = CountCache::new();
            f.cfs.reads.clear_log();
            {
                let mut it = f.t.iter_cached(&mut cache);
                it.seek_for_prev(&key)
                    .unwrap_or_else(|e| panic!("{name}: group {g}: seek_for_prev: {e}"));
                let e = it
                    .prev()
                    .unwrap_or_else(|e| panic!("{name}: group {g}: prev: {e}"))
                    .map(|e| (e.key.to_vec(), e.seq));
                assert_eq!(e, Some((key.clone(), seq)), "{name}: group {g}: the entry");
            }
            let reads = group_reads(&f.cfs.reads.log(), &f.geo, name);
            assert_eq!(
                reads,
                vec![(f.geo.page[g as usize], f.geo.len[g as usize])],
                "{name}: seek_for_prev to group {g}'s last key: reads (first page, pages)"
            );
            assert_eq!(
                cache.inserted(),
                f.geo.pages_of([g]),
                "{name}: group {g}: pages inserted"
            );
        }
    }
}

/// The index of group `g`'s first entry.
fn first_entry(f: &Opened, g: u32) -> usize {
    f.want
        .iter()
        .position(|e| f.geo.group_of(&e.key, e.seq) >= g)
        .expect("test bug: a group with no entry")
}

/// A model whose key `k/hot` has `versions` versions between 300 short
/// keys on each side, inline (`C` = `O` = 2,048).
fn chain_model(versions: u64) -> Model {
    let mut rng = SimRng::new(0x048B_C4A1 ^ versions);
    let mut m = Model::default();
    for k in 0..300u64 {
        m.put(
            format!("a/{k:05}").as_bytes(),
            10 + k,
            Kind::Value,
            &value_bytes(&mut rng, 20),
        );
        m.put(
            format!("z/{k:05}").as_bytes(),
            10 + k,
            Kind::Value,
            &value_bytes(&mut rng, 20),
        );
    }
    for s in 0..versions {
        m.put(b"k/hot", 1000 + s, Kind::Value, &value_bytes(&mut rng, 24));
    }
    m
}

/// `seek_for_prev` to a key whose versions start in group `g` and end in
/// group `g + 1` (`CONT_NEXT` on `g`): the first `prev` returns the key's
/// oldest version, the reads reach group `g + 1` and nothing after it, and
/// only groups `g` and `g + 1` are inserted; walking back through every
/// version reads nothing after `g + 1` either.
#[test]
fn seek_for_prev_to_a_key_continuing_past_its_group_reads_the_next_group_too() {
    let o = topts_co(2048, 2048);
    // The fewest versions whose chain spans exactly two groups.
    let (m, f, g0) = (8..400u64)
        .step_by(4)
        .find_map(|v| {
            let m = chain_model(v);
            let f = open_model("chain", &m, &o, scalar());
            let gs: std::collections::BTreeSet<u32> = f
                .want
                .iter()
                .filter(|e| e.key == b"k/hot")
                .map(|e| f.geo.group_of(&e.key, e.seq))
                .collect();
            (gs.len() == 2).then(|| {
                let g0 = *gs.iter().next().unwrap();
                (m, f, g0)
            })
        })
        .expect("test bug: no version count spans two groups");
    let n = f.geo.groups();
    assert!(
        g0 + 2 < n,
        "test bug: the chain's groups are the table's last"
    );
    let oldest = m.0[&b"k/hot".to_vec()].keys().last().unwrap().0;
    let versions = m.0[&b"k/hot".to_vec()].len();
    let end = (u64::from(f.geo.page[g0 as usize + 1]) + f.geo.len[g0 as usize + 1]) * PS_BYTES;
    for cached in [true, false] {
        let ctx = if cached { "cached" } else { "direct" };
        let mut cache = CountCache::new();
        f.cfs.reads.clear_log();
        {
            let walk = |it: &mut dyn FnMut() -> Option<(Vec<u8>, u64)>| {
                let first = it();
                assert_eq!(
                    first,
                    Some((b"k/hot".to_vec(), oldest)),
                    "{ctx}: the first prev after seek_for_prev"
                );
                let reads = f.cfs.reads.log();
                assert!(
                    reads
                        .iter()
                        .any(|&(off, len)| off + len == end || (off < end && off + len >= end)),
                    "{ctx}: group {} (where the versions end) was not read: {reads:?}",
                    g0 + 1
                );
                for _ in 1..versions {
                    let e = it().expect("a version");
                    assert_eq!(e.0, b"k/hot".to_vec(), "{ctx}: a version");
                }
            };
            if cached {
                let mut it = f.t.iter_cached(&mut cache);
                it.seek_for_prev(b"k/hot").unwrap();
                walk(&mut || it.prev().unwrap().map(|e| (e.key.to_vec(), e.seq)));
            } else {
                let mut it = f.t.iter();
                it.seek_for_prev(b"k/hot").unwrap();
                walk(&mut || it.prev().unwrap().map(|e| (e.key.to_vec(), e.seq)));
            }
        }
        let after = f
            .cfs
            .reads
            .log()
            .into_iter()
            .filter(|&(off, len)| off + len > end && off < u64::from(f.geo.group_pages) * PS_BYTES)
            .collect::<Vec<_>>();
        assert!(
            after.is_empty(),
            "{ctx}: reads past group {} (the chain's last): {after:?}",
            g0 + 1
        );
        if cached {
            let ins = cache.inserted();
            assert!(
                ins.is_subset(&f.geo.pages_of([g0, g0 + 1])),
                "{ctx}: inserted pages outside groups {g0} and {}: {ins:?}",
                g0 + 1
            );
            assert!(
                ins.contains(&(f.geo.page[g0 as usize + 1], PageClass2::Key)),
                "{ctx}: group {} not inserted",
                g0 + 1
            );
        }
    }
    let _: &Geometry = &f.geo;
}

const PS_BYTES: u64 = PAGE as u64;

// ───────────────────────────── hostile ─────────────────────────────

/// Ruling 2(c) in reverse (named; canary `RevSkipsContCheck`).
#[test]
fn hostile_cont_next_cleared_is_corruption_in_reverse() {
    reverse_cont_next_cleared_is_corruption();
}

/// The mirror: a middle key page's `CONT_PREV` cleared (its first entry
/// still the previous page's key), the page before keeping `CONT_NEXT`.
#[test]
fn hostile_cont_prev_cleared_is_corruption_in_reverse() {
    let (m, base) = base_versions();
    let refs = &base.region.refs;
    let i = (1..refs.len() - 1)
        .find(|&i| le16(&base.pages[refs[i].page as usize], 0x02) & CONT_PREV != 0)
        .expect("test bug: no middle key page with CONT_PREV");
    let p = refs[i].page;
    let mut pages = base.pages.clone();
    let flags = le16(&pages[p as usize], 0x02) & !CONT_PREV;
    put16(&mut pages[p as usize], 0x02, flags);
    reseal(&mut pages[p as usize], seed_of(&ID));
    assert_reverse_hostile(
        &pages,
        base.n_pages(),
        &m,
        &format!("CONT_PREV cleared on key page {p} (ordinal {i})"),
    );
}

/// `CONT_NEXT` set on a key page and `CONT_PREV` on the next, whose first
/// key differs from the page before's last: the link agrees, but the pair
/// is out of internal order across the pages (`order_across`: a greater
/// key with `CONT_PREV`).
#[test]
fn hostile_cont_set_across_distinct_keys_is_corruption_in_reverse() {
    let (m, base) = base_inline();
    let refs = &base.region.refs;
    let i = refs.len() / 2;
    let (a, b) = (refs[i].page, refs[i + 1].page);
    let mut pages = base.pages.clone();
    let fa = le16(&pages[a as usize], 0x02) | CONT_NEXT;
    put16(&mut pages[a as usize], 0x02, fa);
    reseal(&mut pages[a as usize], seed_of(&ID));
    let fb = le16(&pages[b as usize], 0x02) | CONT_PREV;
    put16(&mut pages[b as usize], 0x02, fb);
    reseal(&mut pages[b as usize], seed_of(&ID));
    assert_reverse_hostile(
        &pages,
        base.n_pages(),
        &m,
        &format!("CONT_NEXT on key page {a}, CONT_PREV on {b}, distinct keys"),
    );
}

/// Inline values only (`C` = 2,048, values under 100 bytes): `g3a_hostile`'s
/// `base_inline`.
fn base_inline() -> (Model, RefTable) {
    let mut rng = SimRng::new(0x0038_0004);
    let mut m = Model::default();
    for k in 0..1500u32 {
        let len = rng.below(100) as usize;
        m.put(
            format!("inl/{k:06}").as_bytes(),
            10 + u64::from(k),
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
    }
    let t = ref_table(&m, &topts_co(2048, 0), ID, 1);
    assert_eq!(t.footer.group_pages, t.footer.key_pages, "test bug: runs");
    assert!(t.footer.key_pages >= 4, "test bug: few key pages");
    (m, t)
}

/// Review ruling 1 (slice 048b): the first entry of key page `b`
/// (ordinal `i + 1`) replaced by the second-to-last key of the group
/// before (ordinal `i`), the page rebuilt by the reference writer,
/// restamped at `b` and resealed. It is valid by itself, and it agrees
/// with its own level 0 separator (its last entry), `run` and `front`
/// (asserted), and both `CONT` bits are clear: only `order_across` of its
/// first entry against the group before's last catches it, in reverse
/// when the walk steps from `b` back to `a`. Cached and direct.
#[test]
fn hostile_first_entry_before_the_previous_groups_last_is_corruption_in_reverse() {
    let (m, base) = base_inline();
    let ents = m.entries();
    let refs = &base.region.refs;
    let i = refs.len() / 2;
    let pa = &base.region.partition[i];
    let pb = &base.region.partition[i + 1];
    assert!(
        pa.len() >= 2 && pb.len() >= 2,
        "test bug: groups {i}, {} too small",
        i + 1
    );
    let mut mb = Model::default();
    for (j, e) in ents[pb.clone()].iter().enumerate() {
        let key = if j == 0 {
            ents[pa.end - 2].key.clone()
        } else {
            e.key.clone()
        };
        mb.put(&key, e.seq, e.kind, &e.value);
    }
    let rt = ref_table(&mb, &topts_co(2048, 0), ID, 1);
    assert_eq!(
        rt.region.refs.len(),
        1,
        "test bug: the forgery is one key page"
    );
    let r0 = &rt.region.refs[0];
    let rb = &refs[i + 1];
    assert_eq!(
        (r0.run, r0.front, &r0.last_key, r0.last_seq),
        (rb.run, rb.front, &rb.last_key, rb.last_seq),
        "test bug: the forged page does not fit group {}'s level 0 entry",
        i + 1
    );
    let b = rb.page;
    let mut pages = base.pages.clone();
    pages[b as usize] = rt.pages[r0.page as usize];
    restamp(&mut pages, b);
    assert_eq!(
        le16(&pages[b as usize], 0x02) & (CONT_PREV | CONT_NEXT),
        0,
        "test bug: CONT bits on the forged page"
    );
    let forged = (ents[pa.end - 2].key.clone(), ents[pb.start].seq);
    let what = format!(
        "key page {b} (group {}): first entry before group {i}'s last",
        i + 1
    );
    let want: Vec<Got> = ents.iter().rev().map(own_model).collect();
    for k in levels() {
        for cached in [true, false] {
            let ctx = format!(
                "{what}: level {}, {}",
                k.level(),
                if cached { "cached" } else { "direct" }
            );
            let (fs, path) = fs_with(&pages, &ID);
            let t = Table2::open_with_kernels(&fs, &path, base.n_pages(), ID, k)
                .unwrap_or_else(|e| panic!("{ctx}: test bug: open: {e}"));
            let r = no_panic(|| {
                let mut cache = PageCache::new();
                if cached {
                    reverse_until_err(&mut t.iter_cached(&mut cache))
                } else {
                    reverse_until_err(&mut t.iter())
                }
            })
            .unwrap_or_else(|p| panic!("{ctx}: panicked: {p}"));
            let (got, end) = r;
            // Every entry before the error is the model's, but for the
            // last one returned, which may be the forged page's own entry
            // 0: R4 checks the pair when the walk moves from the page to
            // the one before, after the page's entries.
            let mut n = got.len();
            if n > 0 && (got[n - 1].0.clone(), got[n - 1].1) == forged {
                n -= 1;
            }
            if let Some(j) = (0..n).find(|&j| want.get(j) != Some(&got[j])) {
                panic!(
                    "{ctx}: reverse entry {j} is {:?}@{}, not the model's",
                    got[j].0.escape_ascii().to_string(),
                    got[j].1
                );
            }
            match end {
                Err(Error::Corruption(_)) => {}
                Err(e) => panic!("{ctx}: not Corruption: {e}"),
                Ok(()) => panic!(
                    "{ctx}: the hostile table was read whole in reverse ({} entries)",
                    got.len()
                ),
            }
        }
    }
}

/// Every entry from `seek_to_last` back, by `prev`, until the start or
/// the first error (or past the entry count of any fixture here).
fn reverse_until_err<C: gluon_storage::table2::Table2Cache + ?Sized>(
    it: &mut Table2Iter<'_, C>,
) -> (Vec<Got>, Result<(), Error>) {
    let mut out = Vec::new();
    if let Err(e) = it.seek_to_last() {
        return (out, Err(e));
    }
    loop {
        match it.prev() {
            Ok(Some(e)) => out.push(own_entry(&e)),
            Ok(None) => return (out, Ok(())),
            Err(e) => return (out, Err(e)),
        }
        if out.len() > 1_000_000 {
            return (out, Ok(()));
        }
    }
}

/// Review ruling 3 (slice 048b): `base_versions`'s hot key spans groups
/// `g0`, `g0 + 1`, ...; group `g0 + 1` is damaged by `damage`. A
/// `seek_for_prev` on the hot key must load it (the versions continue
/// past `g0`: `CONT_NEXT`), and fails. After that error, no `prev` returns
/// an entry: each is `Ok(None)` or an error, never the entries of a group
/// the failed seek had loaded. The forward control: `seek` to the hot key,
/// `next` until the same group fails, then no `next` returns an entry
/// either. Cached and direct.
fn no_entries_after_a_failed_reverse_seek(what: &str, damage: impl Fn(&mut PageBuf)) {
    let (_, base) = base_versions();
    let refs = &base.region.refs;
    let g0 = (0..refs.len())
        .find(|&g| le16(&base.pages[refs[g].page as usize], 0x02) & CONT_NEXT != 0)
        .expect("test bug: no chain");
    assert!(g0 + 2 < refs.len(), "test bug: the chain ends the table");
    let p = refs[g0 + 1].page;
    let mut pages = base.pages.clone();
    damage(&mut pages[p as usize]);
    let ctx = format!(
        "{what} on key page {p} (group {}, the hot key's second)",
        g0 + 1
    );
    let (fs, path) = fs_with(&pages, &ID);
    let t = Table2::open_with_kernels(&fs, &path, base.n_pages(), ID, scalar())
        .unwrap_or_else(|e| panic!("{ctx}: test bug: open: {e}"));
    for cached in [true, false] {
        let ctx = format!("{ctx}, {}", if cached { "cached" } else { "direct" });
        let r = no_panic(|| -> Vec<String> {
            let mut out = Vec::new();
            if cached {
                let mut cache = PageCache::new();
                after_error_reverse(&mut t.iter_cached(&mut cache), &mut out);
                let mut cache = PageCache::new();
                after_error_forward(&mut t.iter_cached(&mut cache), &mut out);
            } else {
                after_error_reverse(&mut t.iter(), &mut out);
                after_error_forward(&mut t.iter(), &mut out);
            }
            out
        })
        .unwrap_or_else(|p| panic!("{ctx}: panicked: {p}"));
        assert!(r.is_empty(), "{ctx}:\n  {}", r.join("\n  "));
    }
}

/// `seek_for_prev(hot)` fails; then five `prev` calls, none of which may
/// return an entry.
fn after_error_reverse<C: gluon_storage::table2::Table2Cache + ?Sized>(
    it: &mut Table2Iter<'_, C>,
    out: &mut Vec<String>,
) {
    match it.seek_for_prev(b"hot") {
        Err(Error::Corruption(_)) => {}
        other => {
            out.push(format!(
                "test bug: reverse: seek_for_prev(hot) gave {:?}, want Corruption",
                other.map(|()| "Ok")
            ));
            return;
        }
    }
    for n in 0..5 {
        if let Ok(Some(e)) = it.prev() {
            out.push(format!(
                "reverse: prev {n} after the failed seek_for_prev returned an entry {:?}@{}",
                e.key.escape_ascii().to_string(),
                e.seq
            ));
            return;
        }
    }
}

/// The forward control: `seek(hot)`, `next` until the damaged group
/// fails, then five `next` calls, none of which may return an entry.
fn after_error_forward<C: gluon_storage::table2::Table2Cache + ?Sized>(
    it: &mut Table2Iter<'_, C>,
    out: &mut Vec<String>,
) {
    if let Err(e) = it.seek(b"hot") {
        out.push(format!("test bug: forward: seek(hot): {e}"));
        return;
    }
    let mut failed = false;
    for _ in 0..10_000 {
        match it.next() {
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(_) => {
                failed = true;
                break;
            }
        }
    }
    if !failed {
        out.push("test bug: forward: the damaged group gave no error".into());
        return;
    }
    for n in 0..5 {
        if let Ok(Some(e)) = it.next() {
            out.push(format!(
                "forward: next {n} after the error returned an entry {:?}@{}",
                e.key.escape_ascii().to_string(),
                e.seq
            ));
            return;
        }
    }
}

#[test]
fn no_prev_returns_an_entry_after_a_reverse_seek_fails_on_a_flipped_bit() {
    no_entries_after_a_failed_reverse_seek("a flipped bit", |p| p[0x300] ^= 0x10);
}

#[test]
fn no_prev_returns_an_entry_after_a_reverse_seek_fails_on_a_cont_mismatch() {
    no_entries_after_a_failed_reverse_seek("CONT_PREV cleared (resealed)", |p| {
        let f = le16(p, 0x02) & !CONT_PREV;
        put16(p, 0x02, f);
        reseal(p, seed_of(&ID));
    });
}

/// Restamps page `to` of `pages` with its own position and reseals it.
fn restamp(pages: &mut [PageBuf], to: u32) {
    put32(&mut pages[to as usize], 0xFF0, to);
    reseal(&mut pages[to as usize], seed_of(&ID));
}

/// Two adjacent one-page groups swapped, each restamped with its own
/// position and resealed: each page valid alone; across the pair the
/// entries are out of order, and neither page's last entry is its level 0
/// separator any more.
#[test]
fn hostile_adjacent_groups_swapped_is_corruption_in_reverse() {
    let (m, base) = base_inline();
    let refs = &base.region.refs;
    let i = refs.len() / 2;
    let (a, b) = (refs[i].page, refs[i + 1].page);
    assert_eq!(b, a + 1, "test bug: not adjacent");
    let mut pages = base.pages.clone();
    pages.swap(a as usize, b as usize);
    restamp(&mut pages, a);
    restamp(&mut pages, b);
    assert_reverse_hostile(
        &pages,
        base.n_pages(),
        &m,
        &format!("key pages {a} and {b} (groups {i}, {}) swapped", i + 1),
    );
}

/// Ruling 2(a): two key pages named by one level 0 page, with the same
/// `run` and `front`, swapped, restamped and resealed: only the rule "a
/// key page's last entry is its level 0 separator" stops it.
#[test]
fn hostile_last_entry_disagrees_with_its_separator_in_reverse() {
    let (m, base) = base_inline();
    let refs = &base.region.refs;
    let i = (0..refs.len() - 1)
        .rev()
        .find(|&i| {
            refs[i].run == refs[i + 1].run
                && refs[i].front == refs[i + 1].front
                && level0_slot(&base, i).0 == level0_slot(&base, i + 1).0
        })
        .expect("test bug: no two adjacent key pages on one level 0 page");
    let (a, b) = (refs[i].page, refs[i + 1].page);
    let mut pages = base.pages.clone();
    pages.swap(a as usize, b as usize);
    restamp(&mut pages, a);
    restamp(&mut pages, b);
    assert_reverse_hostile(
        &pages,
        base.n_pages(),
        &m,
        &format!("key pages {a} and {b} swapped within one level 0 page"),
    );
}

// ───────────────────────────── bit flips ─────────────────────────────

/// A flipped bit, no reseal, in group `g`'s key page (or its first run
/// page).
fn flipped(name: &str, m: &Model, run: bool) -> (Opened, u32, u32) {
    let o = topts_co(512, 0);
    let (mut pages, meta) = build_pages(m, &o, ID, scalar(), name);
    let probe = open_model(name, m, &o, scalar());
    let n = probe.geo.groups();
    let g = (n / 2..n - 3)
        .find(|&g| !run || probe.geo.len[g as usize] > 1)
        .expect("test bug: no group to flip");
    let p = probe.geo.page[g as usize] + u32::from(run);
    pages[p as usize][if run { 0x40 } else { 0x300 }] ^= 0x10;
    (open_built(name, &pages, meta.pages, m, scalar()), g, p)
}

/// A flipped bit in a group the reverse walk reaches: `Corruption` from
/// the `prev` that reaches it, after exactly the entries of the groups
/// after it, and no page of that group cached.
#[test]
fn a_flipped_bit_in_a_group_reached_in_reverse_is_corruption_and_not_cached() {
    for (name, m, run) in [("e-inline", e_inline(), false), ("e-runs", e_runs(), true)] {
        let (f, g, p) = flipped(name, &m, run);
        let ctx = format!("{name}: page {p} (group {g}) flipped");
        let after = f.want.len() - first_entry(&f, g + 1);
        for cached in [true, false] {
            let ctx = format!("{ctx}, {}", if cached { "cached" } else { "direct" });
            let mut cache = CountCache::new();
            let r = no_panic(|| {
                if cached {
                    reverse_checked(&mut f.t.iter_cached(&mut cache), &f.want)
                } else {
                    reverse_checked(&mut f.t.iter(), &f.want)
                }
            })
            .unwrap_or_else(|e| panic!("{ctx}: panicked: {e}"));
            match r {
                Err(Error::Corruption(_)) => {}
                other => panic!("{ctx}: {other:?}, want Corruption"),
            }
            if cached {
                let bad = f.geo.pages_of([g]);
                let ins = cache.inserted();
                assert!(
                    ins.is_disjoint(&bad),
                    "{ctx}: pages of the damaged group were cached: {:?}",
                    ins.intersection(&bad).collect::<Vec<_>>()
                );
                // Every group after the damage was reached and cached.
                assert!(
                    f.geo.pages_of(g + 1..f.geo.groups()).is_subset(&ins),
                    "{ctx}: groups after the damage not cached"
                );
            }
            // The entries before the error: exactly the groups after it.
            let mut it_count = 0usize;
            let r = if cached {
                let mut c = CountCache::new();
                let mut it = f.t.iter_cached(&mut c);
                count_until_err(&mut it, &mut it_count)
            } else {
                let mut it = f.t.iter();
                count_until_err(&mut it, &mut it_count)
            };
            assert!(r.is_err(), "{ctx}: no error on the second walk");
            assert_eq!(
                it_count, after,
                "{ctx}: entries before the error (the groups after the damage hold {after})"
            );
        }
    }
}

fn count_until_err<C: gluon_storage::table2::Table2Cache + ?Sized>(
    it: &mut Table2Iter<'_, C>,
    n: &mut usize,
) -> Result<(), Error> {
    it.seek_to_last()?;
    while it.prev()?.is_some() {
        *n += 1;
    }
    Ok(())
}

/// The same flips in a group the reverse walk does not reach: a walk from
/// `seek_to_last` that stops at the first entry of the group after the
/// damage (read-ahead may hold the damaged group; it must not be checked
/// or reported) gives no error; so does a `seek_for_prev` there.
#[test]
fn a_flipped_bit_beyond_where_the_reverse_walk_stops_gives_no_error() {
    for (name, m, run) in [("e-inline", e_inline(), false), ("e-runs", e_runs(), true)] {
        let (f, g, p) = flipped(name, &m, run);
        let ctx = format!("{name}: page {p} (group {g}) flipped");
        let stop = first_entry(&f, g + 1);
        let steps = f.want.len() - stop;
        for cached in [true, false] {
            let ctx = format!("{ctx}, {}", if cached { "cached" } else { "direct" });
            let mut cache = CountCache::new();
            let r = no_panic(|| -> Result<(), Error> {
                let walk = |it: &mut dyn FnMut() -> Result<Option<(Vec<u8>, u64)>, Error>| {
                    for i in 0..steps {
                        let w = &f.want[f.want.len() - 1 - i];
                        let e = it()?;
                        if e != Some((w.key.clone(), w.seq)) {
                            return Err(Error::InvalidArgument(format!("wrong entry {i}")));
                        }
                    }
                    Ok(())
                };
                if cached {
                    let mut it = f.t.iter_cached(&mut cache);
                    it.seek_to_last()?;
                    walk(&mut || Ok(it.prev()?.map(|e| (e.key.to_vec(), e.seq))))?;
                } else {
                    let mut it = f.t.iter();
                    it.seek_to_last()?;
                    walk(&mut || Ok(it.prev()?.map(|e| (e.key.to_vec(), e.seq))))?;
                }
                Ok(())
            })
            .unwrap_or_else(|e| panic!("{ctx}: panicked: {e}"));
            r.unwrap_or_else(|e| panic!("{ctx}: a walk that stops before the damage: {e}"));
            if cached {
                assert!(
                    cache.inserted().is_disjoint(&f.geo.pages_of([g])),
                    "{ctx}: the damaged group was cached though not reached"
                );
            }
            // seek_for_prev to the last key of the group after the damage.
            let (k, s) = f.geo.last[g as usize + 1].clone();
            let mut it = f.t.iter();
            it.seek_for_prev(&k)
                .unwrap_or_else(|e| panic!("{ctx}: seek_for_prev after the damage: {e}"));
            let e = it.prev().unwrap().map(|e| (e.key.to_vec(), e.seq));
            assert_eq!(e, Some((k, s)), "{ctx}: seek_for_prev after the damage");
        }
    }
}
