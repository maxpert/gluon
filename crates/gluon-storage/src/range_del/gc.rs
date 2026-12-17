//! Compaction GC's cursors (slice 049e, design 05 §6.2 and §6.3).
//!
//! - [`GcCursor`]: `gc(k)` of slice 049e §2, the newest sequence at or
//!   below `oldest` of the fragment of `M` (the merged set before any
//!   floor drop) that holds `k`, or 0. It moves with the compaction's merge
//!   key, which only grows, and keeps the span it is in (a fragment, or the
//!   gap before one): a key still inside the span is answered by one
//!   compare; a key past it tries the next span (two more compares), then
//!   locates the key by `FragList::locate` (the SIMD heads search).
//! - [`Beneath`]: "nothing beneath" of §6.3, whether no table at a level
//!   deeper than the output meets a fragment's range (extended bounds,
//!   with their end kinds). One cursor per deeper level; the levels are
//!   sorted and disjoint and the fragments come in key order, so each
//!   cursor only moves forward.
//! - [`run_covers`]: the input skip's test of §2.4 (design 05 §6.5),
//!   whether a lower input lies inside one run of touching upper
//!   fragments whose `gc` is above its sequences.

use std::sync::Arc;

use crate::bounds::{QueryEnd, TableBounds, handle_bounds};
use crate::db::TableHandle;
use crate::key::Seq;

use super::FragList;

/// `gc` of a fragment's sequences (strictly descending): the newest at or
/// below `oldest`, or 0. With `newest` (the `GcIgnoresOldest` canary), the
/// newest sequence whatever `oldest` is.
#[inline]
fn floor_of(seqs: &[Seq], oldest: Seq, newest: bool) -> Seq {
    if newest {
        return seqs.first().copied().unwrap_or(0);
    }
    let p = seqs.partition_point(|&q| q > oldest);
    seqs.get(p).copied().unwrap_or(0)
}

/// `gc(k)` as the merge key grows (module docs).
#[derive(Debug)]
pub(crate) struct GcCursor<'a> {
    list: &'a FragList,
    oldest: Seq,
    /// The `GcIgnoresOldest` canary: every fragment's newest sequence.
    newest: bool,
    /// The span: fragment `i` when `inside`, else the gap before it (`i`
    /// may be `len()`: the gap after the last fragment).
    i: usize,
    inside: bool,
    /// The span's exclusive upper end; `None`: unbounded.
    hi: Option<&'a [u8]>,
    /// `gc` over the span.
    cur: Seq,
}

impl<'a> GcCursor<'a> {
    /// A cursor over `list` (canonical or not: sorted, disjoint), at
    /// `oldest`; `newest` plants the `GcIgnoresOldest` canary.
    pub(crate) fn new(list: &'a FragList, oldest: Seq, newest: bool) -> GcCursor<'a> {
        let mut c = GcCursor {
            list,
            oldest,
            newest,
            i: 0,
            inside: false,
            hi: None,
            cur: 0,
        };
        c.gap(0);
        c
    }

    /// The span becomes the gap before fragment `i`.
    #[inline]
    fn gap(&mut self, i: usize) {
        self.i = i;
        self.inside = false;
        self.hi = (i < self.list.len()).then(|| self.list.start(i));
        self.cur = 0;
    }

    /// The span becomes fragment `i`.
    #[inline]
    fn frag(&mut self, i: usize) {
        self.i = i;
        self.inside = true;
        self.hi = self.list.end(i);
        self.cur = floor_of(self.list.seqs(i), self.oldest, self.newest);
    }

    /// Whether `key` is below fragment `i`'s end.
    #[inline]
    fn below_end(&self, i: usize, key: &[u8]) -> bool {
        self.list.end(i).is_none_or(|e| key < e)
    }

    /// `gc(key)`. Keys come in non-decreasing order.
    #[inline]
    pub(crate) fn gc(&mut self, key: &[u8]) -> Seq {
        if self.hi.is_none_or(|h| key < h) {
            return self.cur;
        }
        self.seek(key)
    }

    /// `key` is at or past the span's end: the next span, else a search.
    fn seek(&mut self, key: &[u8]) -> Seq {
        let n = self.list.len();
        // The next span after the current one: fragment `i` after its gap,
        // or the gap after fragment `i`.
        if !self.inside {
            // `key >= start(i)`, so `i < n`.
            if self.below_end(self.i, key) {
                self.frag(self.i);
                return self.cur;
            }
        } else {
            let j = self.i + 1;
            if j >= n || key < self.list.start(j) {
                self.gap(j);
                return self.cur;
            }
            if self.below_end(j, key) {
                self.frag(j);
                return self.cur;
            }
        }
        match self.list.locate(key) {
            Ok(i) => self.frag(i),
            Err(i) => self.gap(i),
        }
        self.cur
    }
}

/// Slice 049e §2.4 (design 05 §6.5): whether the table bounds `t` lie
/// inside one run of touching fragments of `U`, the merge of `uppers`
/// (each sorted and disjoint; they may overlap one another), whose every
/// fragment has `gc > above`. `gc` of a fragment of `U` is the largest of
/// the uppers' `gc` there (the merge unions the lists), so a key is in
/// such a run exactly when some upper fragment holding it has `gc >
/// above`; and a run of touching fragments is a gap-free union. The walk
/// starts at `t.smallest` and moves to the furthest end of the qualifying
/// fragments that hold the position, until it passes `t`'s end by its
/// kind ([`TableBounds::ends_before`]: an inclusive `largest < end`, an
/// exclusive `largest <= end`, an unbounded `t` only past an unbounded
/// fragment). Each step moves strictly forward. `newest`: the
/// `SkipIgnoresSnapshot` canary (a fragment's newest sequence, not `gc`).
pub(crate) fn run_covers(
    uppers: &[&FragList],
    oldest: Seq,
    newest: bool,
    above: Seq,
    t: TableBounds<'_>,
) -> bool {
    let mut pos: &[u8] = t.smallest;
    loop {
        // The furthest end of a qualifying fragment that holds `pos`.
        let mut reach: Option<&[u8]> = None;
        for l in uppers {
            let Ok(i) = l.locate(pos) else { continue };
            if floor_of(l.seqs(i), oldest, newest) <= above {
                continue;
            }
            match l.end(i) {
                // Unbounded: every key from `pos` on is covered.
                None => return true,
                Some(e) => {
                    if reach.is_none_or(|r| e > r) {
                        reach = Some(e);
                    }
                }
            }
        }
        let Some(e) = reach else {
            return false;
        };
        if t.ends_before(e) {
            return true;
        }
        pos = e;
    }
}

/// "Nothing beneath" (module docs): the deeper levels' tables, each level
/// sorted and disjoint, as the job took them from the picked version.
#[derive(Debug)]
pub(crate) struct Beneath<'a> {
    levels: &'a [Vec<Arc<TableHandle>>],
    /// Per level, the first table that does not end before the last
    /// fragment asked.
    at: Vec<usize>,
}

impl<'a> Beneath<'a> {
    pub(crate) fn new(levels: &'a [Vec<Arc<TableHandle>>]) -> Beneath<'a> {
        Beneath {
            levels,
            at: vec![0; levels.len()],
        }
    }

    /// Whether no deeper table's extended bounds meet `[start, end)`
    /// (`end = None`: unbounded). Fragments are asked in key order.
    pub(crate) fn nothing(&mut self, start: &[u8], end: Option<&[u8]>) -> bool {
        let hi = match end {
            Some(e) => QueryEnd::Exclusive(e),
            None => QueryEnd::Unbounded,
        };
        for (level, at) in self.levels.iter().zip(self.at.iter_mut()) {
            // A table that ends before `start` meets no later fragment.
            while *at < level.len() && handle_bounds(&level[*at]).ends_before(start) {
                *at += 1;
            }
            if level
                .get(*at)
                .is_some_and(|t| handle_bounds(t).overlaps(start, hi))
            {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::range_del::FragListBuilder;

    fn list(frags: &[(&str, Option<&str>, &[Seq])]) -> FragList {
        let mut b = FragListBuilder::with_capacity(frags.len(), 64, 256);
        for (s, e, q) in frags {
            b.push(s.as_bytes(), e.map(str::as_bytes), q).unwrap();
        }
        b.finish()
    }

    /// The oracle: the fragment holding `key`, by a linear scan.
    fn oracle(l: &FragList, key: &[u8], oldest: Seq) -> Seq {
        (0..l.len())
            .find(|&i| l.start(i) <= key && l.end(i).is_none_or(|e| key < e))
            .map_or(0, |i| floor_of(l.seqs(i), oldest, false))
    }

    #[test]
    fn gc_cursor_matches_a_linear_scan() {
        let l = list(&[
            ("b", Some("d"), &[9, 5, 2]),
            ("d", Some("f"), &[7]),
            ("h", Some("j"), &[3]),
            ("m", Some("p"), &[12, 4]),
            ("p", Some("q"), &[11]),
            ("t", None, &[6, 1]),
        ]);
        let keys = [
            "a", "b", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "m", "n", "o", "p", "q",
            "r", "t", "u", "z",
        ];
        for oldest in [0, 2, 4, 5, 6, 8, 10, 11, 12, 20] {
            // Every subsequence step size, so the cursor both steps and
            // searches.
            for stride in 1..=4 {
                let mut c = GcCursor::new(&l, oldest, false);
                for k in keys.iter().step_by(stride) {
                    assert_eq!(
                        c.gc(k.as_bytes()),
                        oracle(&l, k.as_bytes(), oldest),
                        "key {k}, oldest {oldest}, stride {stride}"
                    );
                }
            }
        }
    }

    #[test]
    fn gc_cursor_on_an_empty_list() {
        let l = FragList::empty();
        let mut c = GcCursor::new(&l, 10, false);
        assert_eq!(c.gc(b"a"), 0);
        assert_eq!(c.gc(b"z"), 0);
    }

    /// `run_covers`'s oracle: every key of `t` that could start an
    /// uncovered stretch (its smallest, and every fragment bound inside it)
    /// has some upper fragment with `gc > above` holding it. A gap in the
    /// union is `[e, s)` for a bound `e` (or `t.smallest`), so checking
    /// those keys is enough.
    fn covers_oracle(uppers: &[&FragList], oldest: Seq, above: Seq, t: TableBounds<'_>) -> bool {
        let mut keys: Vec<&[u8]> = vec![t.smallest];
        for l in uppers {
            for i in 0..l.len() {
                keys.push(l.start(i));
                if let Some(e) = l.end(i) {
                    keys.push(e);
                }
            }
        }
        keys.into_iter()
            .filter(|k| t.contains(k))
            .all(|k| uppers.iter().any(|l| oracle(l, k, oldest) > above))
    }

    #[test]
    fn run_covers_matches_the_oracle() {
        use crate::bounds::End;
        // A deterministic generator (no ambient randomness).
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let key = |i: u64| format!("k{i:02}").into_bytes();
        for _ in 0..3_000 {
            // 1 to 3 upper lists over keys k00..k20, each sorted and
            // disjoint, some touching.
            let lists: Vec<FragList> = (0..1 + next(3))
                .map(|_| {
                    let mut b = FragListBuilder::with_capacity(8, 16, 64);
                    let mut at = next(4);
                    while at < 20 {
                        let len = 1 + next(5);
                        let end = at + len;
                        let seqs: Vec<Seq> = {
                            let mut q: Vec<Seq> = (0..1 + next(3)).map(|_| 1 + next(30)).collect();
                            q.sort_unstable_by(|a, b| b.cmp(a));
                            q.dedup();
                            q
                        };
                        let e = if end >= 20 && next(3) == 0 {
                            None
                        } else {
                            Some(key(end))
                        };
                        let unbounded = e.is_none();
                        b.push(&key(at), e.as_deref(), &seqs).unwrap();
                        if unbounded {
                            break;
                        }
                        at = end + next(2);
                    }
                    b.finish()
                })
                .collect();
            let refs: Vec<&FragList> = lists.iter().collect();
            let lo = next(22);
            let hi = lo + next(6);
            let (largest, end) = match next(3) {
                0 => (key(hi), End::Inclusive),
                1 => (key(hi + 1), End::Exclusive),
                _ => (Vec::new(), End::Unbounded),
            };
            let smallest = key(lo);
            let t = TableBounds {
                smallest: &smallest,
                largest: &largest,
                end,
            };
            let oldest = 1 + next(32);
            let above = next(32);
            assert_eq!(
                run_covers(&refs, oldest, false, above, t),
                covers_oracle(&refs, oldest, above, t),
                "{t:?}, oldest {oldest}, above {above}, lists {lists:?}"
            );
        }
    }

    #[test]
    fn gc_cursor_canary_reads_the_newest() {
        let l = list(&[("b", Some("d"), &[9, 5])]);
        assert_eq!(GcCursor::new(&l, 6, false).gc(b"c"), 5);
        assert_eq!(GcCursor::new(&l, 6, true).gc(b"c"), 9);
    }

    // -----------------------------------------------------------------------
    // Speed proof (slice 049e §6; §12 red-test answer 4; gate §12.7)

    /// The bench's keys: `k{i:015}`, 16 bytes, as `getpath_bench` and
    /// `rdel_bench` build them.
    fn bench_key(i: u64) -> Vec<u8> {
        format!("k{i:015}").into_bytes()
    }

    fn bench_env(name: &str, default: u64) -> u64 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    }

    /// `n` fragments over `keys` keys of stride `keys / n`, each of one
    /// sequence (`j + 1`): `dense`, each fragment covers its whole stride
    /// (touching: every key is inside one); else 1 key in 64 of its stride
    /// is inside one (the first `stride / 64`).
    fn bench_list(n: u64, keys: u64, dense: bool) -> FragList {
        let mut b = FragListBuilder::with_capacity(n as usize, n as usize, 32 * n as usize);
        if n == 0 {
            return b.finish();
        }
        let stride = keys / n;
        let width = if dense { stride } else { (stride / 64).max(1) };
        for j in 0..n {
            let (s, e) = (bench_key(j * stride), bench_key(j * stride + width));
            b.push(&s, Some(&e), &[j + 1]).unwrap();
        }
        b.finish()
    }

    /// Best of `reps` timings of `f`, in ns per op over `ops` ops.
    fn best_ns(reps: u32, ops: u64, mut f: impl FnMut() -> u64) -> f64 {
        let mut best = f64::MAX;
        let mut sink = 0u64;
        for _ in 0..reps {
            let t = std::time::Instant::now();
            sink = sink.wrapping_add(f());
            let ns = t.elapsed().as_nanos() as f64 / ops as f64;
            best = best.min(ns);
        }
        std::hint::black_box(sink);
        best
    }

    /// Slice 049e §6, cell `gc_cursor` (lib-level, B only; ignored: runs
    /// with the maintainer's approval token). Rows
    /// `gc_bench row: label=.. pass=.. level=.. cell=.. ..`:
    ///
    /// - `gc_cursor`: ns per user key for `GcCursor::gc` as the merge key
    ///   advances over `GLUON_GC_BENCH_KEYS` (default 1,048,576) ascending
    ///   keys, at 0, 16, 256 and 4,096 fragments of `M`, keys `dense`
    ///   (every key inside a fragment) and `sparse` (1 in 64).
    /// - `cover_seq`: `FragList::cover` on the same list and key stream
    ///   (the same pass, the same binary).
    /// - `cover_rand`: `FragList::cover` on the same list with the keys in
    ///   a random order (P2's `cover` shape: no locality). Gate (§12.7):
    ///   `gc_cursor` <= 1.10 x `cover` at the same fragment count, per user
    ///   key; both references are reported, `cover_rand` being P2's.
    /// - `beneath`: ns per fragment for `Beneath::nothing` over 4,096
    ///   sparse fragments, against 1, 16 and 256 deeper tables of one
    ///   level (disjoint, tiling the keys), all fragments asked in order.
    ///
    /// Allocations: none per op (the cursor and `Beneath` hold indices);
    /// the `beneath` row's time includes one `Beneath::new` (its per-level
    /// vector) per round of 4,096 fragments, as a job makes one.
    ///
    /// ```sh
    /// GLUON_SIMD=neon GLUON_GC_BENCH_PASS=1 $LIB_BIN --ignored --nocapture --exact \
    ///   range_del::gc::tests::gc_cursor_bench
    /// ```
    #[test]
    #[ignore = "benchmark: run with the maintainer's approval token"]
    fn gc_cursor_bench() {
        use crate::budget::{Ledger, Limits};
        use crate::fs::{Fs, SimFs, SimRng};
        use crate::key::MAX_SEQ;
        use crate::manifest::TableMeta;
        use crate::table_cache::TableCache;

        let keys = bench_env("GLUON_GC_BENCH_KEYS", 1 << 20);
        let reps = bench_env("GLUON_GC_BENCH_REPS", 5) as u32;
        let pass = std::env::var("GLUON_GC_BENCH_PASS").unwrap_or_else(|_| "0".into());
        let label = std::env::var("GLUON_GC_BENCH_LABEL").unwrap_or_else(|_| "B".into());
        let level = gluon_simd::kernels().level().name();
        let row = |cell: &str, rest: &str| {
            println!("gc_bench row: label={label} pass={pass} level={level} cell={cell} {rest}");
        };
        // The keys, flat: 16 bytes each, ascending.
        let flat: Vec<u8> = (0..keys).flat_map(bench_key).collect();
        let key = |i: u64| &flat[(i * 16) as usize..(i * 16 + 16) as usize];
        let mut order: Vec<u64> = (0..keys).collect();
        let mut rng = SimRng::new(49_046);
        for i in (1..order.len()).rev() {
            let j = rng.below(i as u64 + 1) as usize;
            order.swap(i, j);
        }
        for dense in [true, false] {
            let shape = if dense { "dense" } else { "sparse" };
            for n in [0u64, 16, 256, 4_096] {
                let l = bench_list(n, keys, dense);
                let rest = format!("fragments={n} keys={shape} ops={keys}");
                let gc = best_ns(reps, keys, || {
                    let mut c = GcCursor::new(&l, MAX_SEQ, false);
                    (0..keys).map(|i| c.gc(key(i))).fold(0, u64::wrapping_add)
                });
                row("gc_cursor", &format!("{rest} ns_per_op={gc:.2}"));
                let seq = best_ns(reps, keys, || {
                    (0..keys)
                        .map(|i| l.cover(key(i), MAX_SEQ))
                        .fold(0, u64::wrapping_add)
                });
                row("cover_seq", &format!("{rest} ns_per_op={seq:.2}"));
                let rand = best_ns(reps, keys, || {
                    order
                        .iter()
                        .map(|&i| l.cover(key(i), MAX_SEQ))
                        .fold(0, u64::wrapping_add)
                });
                row("cover_rand", &format!("{rest} ns_per_op={rand:.2}"));
                row(
                    "gc_ratio",
                    &format!(
                        "{rest} gc_over_cover_seq={:.3} gc_over_cover_rand={:.3}",
                        gc / seq,
                        gc / rand
                    ),
                );
            }
        }
        // `Beneath`: deeper tables of one level, tiling the keys.
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        let ledger = Arc::new(Ledger::new(Limits {
            budget: 1 << 40,
            memtables: 1 << 30,
            block_cache: 1 << 30,
            background: 1 << 30,
            metadata: 1 << 30,
        }));
        let cache = TableCache::new(fs, "/bench".into(), None, ledger, 1 << 10);
        let frags = bench_list(4_096, keys, false);
        let rounds = bench_env("GLUON_GC_BENCH_BENEATH_ROUNDS", 256);
        for t in [1u64, 16, 256] {
            let span = keys / t;
            let level: Vec<Arc<TableHandle>> = (0..t)
                .map(|i| {
                    cache.handle(
                        TableMeta {
                            number: i + 1,
                            size: 4096,
                            smallest: bench_key(i * span),
                            largest: bench_key((i + 1) * span - 1),
                            min_seq: 1,
                            max_seq: 1,
                            entries: span,
                            nonce: 0,
                            store_uuid: [0; 16],
                            origin_shard: 0,
                            rd: None,
                        },
                        false,
                    )
                })
                .collect();
            let levels = vec![level];
            let ops = rounds * frags.len() as u64;
            let ns = best_ns(reps, ops, || {
                let mut met = 0u64;
                for _ in 0..rounds {
                    let mut b = Beneath::new(&levels);
                    for i in 0..frags.len() {
                        met += u64::from(!b.nothing(frags.start(i), frags.end(i)));
                    }
                }
                met
            });
            row(
                "beneath",
                &format!("fragments=4096 tables={t} ops={ops} ns_per_op={ns:.2}"),
            );
        }
    }
}
