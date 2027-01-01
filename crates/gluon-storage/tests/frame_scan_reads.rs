//! What a range over a table reads, unpacks and allocates. The numbers
//! expected are made from the frames in the file and the rule at the top of
//! `table/iter.rs`.

#[path = "frame_util/alloc.rs"]
mod alloc;
mod frame_store_util;

use std::ops::Range;

use frame_store_util::*;
use gluon_storage::IterOptions;
use gluon_storage::db::{DbIter, RangeBuf};

#[global_allocator]
static GLOBAL: alloc::Counting = alloc::Counting;

const MOST: u64 = 64;
const GAP: u64 = 16;

fn small(i: u64) -> usize {
    100 + (i % 7) as usize * 20
}

/// Every tenth value is of 8,000 bytes that do not pack.
fn mixed(i: u64) -> usize {
    if i.is_multiple_of(10) {
        8_000
    } else {
        small(i)
    }
}

/// Every fifth value is of 40,000 bytes, 10 pages behind its frame.
fn heavy(i: u64) -> usize {
    if matches!(i % 10, 0 | 4) {
        40_000
    } else {
        small(i)
    }
}

/// A row in the middle of a frame, far from both ends of the table.
const LO: u64 = 3_005;

fn frame_of(f: &[FrameInfo], row: u64) -> usize {
    f.partition_point(|f| f.first <= row) - 1
}

/// Packed blocks with a value among `rows`, none of which is empty; `len`: the
/// lengths. An end value packs if its row is odd.
fn blocks(f: &[FrameInfo], rows: Range<u64>, len: fn(u64) -> usize) -> u64 {
    let mut n = 0;
    for f in f {
        for (i, &(_, packed)) in f.blocks.iter().enumerate() {
            n += u64::from(packed && f.rows_of(i).any(|r| rows.contains(&r)));
        }
        if let Some(r) = f.end_row().filter(|r| r % 2 == 1 && rows.contains(r)) {
            n += len(r).div_ceil(16_384) as u64;
        }
    }
    n
}

/// Where a read ends that starts at frame `a` for `n` rows, of which it knows only
/// that frame `a` has one, and that has room for all of them.
fn limited(f: &[FrameInfo], a: usize, n: u64) -> Range<u64> {
    let (mut rows, mut end) = (0, 0);
    for (i, x) in f.iter().enumerate().skip(a) {
        rows += if i == a { 1 } else { x.rows };
        // The end value is the last row.
        end = if rows <= n { x.end } else { x.page + 1 };
        if rows >= n {
            break;
        }
    }
    assert!(end - f[a].page <= MOST);
    f[a].page..end
}

/// The pages that hold `rows`.
fn wanted(f: &[FrameInfo], rows: &Range<u64>) -> Vec<u64> {
    let mut out = Vec::new();
    for f in f {
        let own = f.first..f.first + f.rows;
        if own.end <= rows.start || rows.end <= own.start {
            continue;
        }
        out.push(f.page);
        if f.end_row().is_some_and(|r| rows.contains(&r)) {
            out.extend(f.value.clone());
        }
    }
    out.dedup();
    out
}

/// What holds for every read of a bounded range: at most 64 pages, all wanted
/// ones, never more than 16 others in a row, and no page twice, but for one that
/// ends an end value and holds the start of the next.
fn planned(what: &str, reads: &[Range<u64>], want: &[u64]) {
    let mut seen: Vec<u64> = Vec::new();
    for r in reads {
        assert!(r.end - r.start <= MOST, "{what}: {reads:?}");
        let mut idle = 0;
        for p in r.clone() {
            let shared = p == r.start && reads.iter().any(|r| r.end == p + 1);
            assert!(
                shared || !seen.contains(&p),
                "{what}: page {p} twice: {reads:?}"
            );
            seen.push(p);
            idle = if want.contains(&p) { 0 } else { idle + 1 };
            assert!(idle <= GAP, "{what}: page {p} is not wanted: {reads:?}");
        }
    }
    assert!(want.iter().all(|p| seen.contains(p)), "{what}: {reads:?}");
}

fn one(read: Range<u64>) -> Vec<Range<u64>> {
    vec![read]
}

struct Seen {
    reads: Vec<Range<u64>>,
    blocks: u64,
    allocs: usize,
}

/// Runs `f` twice, the first time to warm the buffers, on a store without a
/// cache.
fn seen(s: &Store, mut f: impl FnMut() -> usize, rows: u64) -> Seen {
    assert_eq!(f() as u64, rows);
    s.reads();
    let before = s.decodes();
    let (n, allocs) = alloc::count(&mut f);
    assert_eq!(n as u64, rows);
    Seen {
        reads: s.reads(),
        blocks: s.decodes() - before,
        allocs,
    }
}

fn show(what: &str, n: u64, s: &Seen) {
    println!(
        "{what:<24} {n:>5} | {:>3} {:>6} {:>5} {:>5}",
        s.reads.len(),
        4 * pages(&s.reads),
        s.blocks,
        s.allocs
    );
}

fn walk(s: &Store, o: IterOptions<'_>, from: &[u8], most: u64) -> usize {
    let mut it = s.db.iter(o).unwrap();
    it.seek(from).unwrap();
    let (mut n, mut bytes) = (0, 0);
    while it.valid() && n < most {
        bytes += it.value().unwrap().len();
        n += 1;
        if n < most {
            it.next().unwrap();
        }
    }
    assert!(bytes > 0);
    n as usize
}

fn walk_back(s: &Store, o: IterOptions<'_>) -> usize {
    let mut it = s.db.iter(o).unwrap();
    it.seek_to_last().unwrap();
    let mut n = 0;
    while it.valid() {
        it.value().unwrap();
        n += 1;
        it.prev().unwrap();
    }
    n
}

fn settled(len: fn(u64) -> usize, rows: u64) -> Store {
    let s = Store::new(0);
    fill(&s, 0..rows, len);
    let s = s.settle();
    // The table is loaded.
    s.db.get(&key(0)).unwrap();
    s.reads();
    s
}

/// Reads of `sizes` frames from frame `at` on, until past frame `last`.
fn runs(
    f: &[FrameInfo],
    at: usize,
    last: usize,
    sizes: impl Iterator<Item = u64>,
) -> Vec<Range<u64>> {
    let (mut at, mut out) = (at, Vec::new());
    for n in sizes {
        if at > last {
            break;
        }
        let to = (at + n as usize - 1).min(last);
        out.push(f[at].page..f[to].end);
        at = to + 1;
    }
    out
}

fn doubling() -> impl Iterator<Item = u64> {
    (0..).map(|i: u32| 1 << i.min(6))
}

/// Without values behind the frames a read is of so many frames.
#[test]
fn no_end_values() {
    let s = settled(small, 12_000);
    let f = frames_of(&s);
    assert!(f.iter().all(|f| f.end - f.page == 1));
    println!(
        "no end values, {} frames; reads KiB blocks allocations",
        f.len()
    );
    let mut buf = RangeBuf::new();
    for n in [10, 100, 1_000] {
        let rows = LO..LO + n;
        let (lo, hi) = (key(2 * rows.start), key(2 * rows.end));
        let (a, z) = (frame_of(&f, rows.start), frame_of(&f, rows.end));
        let packed = blocks(&f, rows.clone(), small);

        // A limit without a bound: as many frames as it needs.
        let mut go = |s: &Store| {
            seen(
                s,
                || {
                    s.db.scan_into(&lo, None, n as usize, &mut buf).unwrap();
                    buf.len()
                },
                n,
            )
        };
        let own = go(&s);
        show("scan_into, limit", n, &own);
        let end = frame_of(&f, rows.end - 1);
        assert_eq!(own.reads, one(limited(&f, a, n)));
        assert_eq!(own.blocks, packed);

        // Bounded: all at once.
        let mut go = |s: &Store| {
            seen(
                s,
                || {
                    s.db.scan_into(&lo, Some(&hi), usize::MAX, &mut buf)
                        .unwrap();
                    buf.len()
                },
                n,
            )
        };
        let own = go(&s);
        show("scan_into, bounded", n, &own);
        assert_eq!(own.reads, runs(&f, a, z, std::iter::repeat(MOST)));
        assert_eq!(own.blocks, packed);

        let opts = IterOptions::default().lower_bound(&lo).upper_bound(&hi);
        let go = |s: &Store| seen(s, || walk(s, opts, &lo, u64::MAX), n);
        let own = go(&s);
        show("iterator, bounded", n, &own);
        if z - a < 4 {
            assert_eq!(own.reads, one(f[a].page..f[z].end));
        } else {
            assert_eq!(own.reads, runs(&f, a, z, doubling()));
        }
        assert_eq!(own.blocks, packed);

        let mut whole = opts;
        whole.whole_range = true;
        let go = |s: &Store| seen(s, || walk(s, whole, &lo, u64::MAX), n);
        let own = go(&s);
        show("iterator, whole", n, &own);
        assert_eq!(own.reads, runs(&f, a, z, std::iter::repeat(MOST)));
        assert_eq!(own.blocks, packed);

        let go = |s: &Store| seen(s, || walk(s, IterOptions::default(), &lo, n), n);
        let own = go(&s);
        show("iterator, unbounded", n, &own);
        let got = own.reads.len();
        assert_eq!(own.reads, runs(&f, a, f.len() - 1, doubling())[..got]);
        assert!(own.reads[got - 1].contains(&f[end].page));
        assert_eq!(own.blocks, packed);

        // In reverse a read ends at the frame that is needed.
        let go = |s: &Store| seen(s, || walk_back(s, opts), n);
        let own = go(&s);
        show("iterator, reverse", n, &own);
        let (mut at, mut want) = (z + 1, Vec::new());
        // It stops at the frame with the lower bound. The row before that is in
        // the same frame here, and tells that the range ends.
        assert!(f[a].first < rows.start);
        for n in [3, 6, 12, 24, 48, 64] {
            if at <= a {
                break;
            }
            let from = at.saturating_sub(n).max(a);
            want.push(f[from].page..f[at - 1].end);
            at = from;
        }
        assert_eq!(own.reads, want);
        // Also of the row before the range, which ends the walk.
        let more = blocks(&f, rows.start - 1..rows.end + 1, small);
        assert!(
            (packed..=more).contains(&own.blocks),
            "{} {packed}",
            own.blocks
        );
    }
}

/// Up to 16 pages behind a frame are read with it.
#[test]
fn some_end_values() {
    let s = settled(mixed, 12_000);
    let f = frames_of(&s);
    assert!(f.iter().all(|f| f.end - f.page - 1 <= GAP));
    println!("one value in ten of 8,000 bytes; reads KiB blocks allocations");
    let mut buf = RangeBuf::new();
    for n in [10, 100, 1_000] {
        let rows = LO..LO + n;
        let (lo, hi) = (key(2 * rows.start), key(2 * rows.end));
        let (a, z) = (frame_of(&f, rows.start), frame_of(&f, rows.end));
        let packed = blocks(&f, rows.clone(), mixed);
        let want = wanted(&f, &rows);
        // As many whole frames as 64 pages hold. The bound is in the last one, so
        // its end value is not wanted.
        let mut all: Vec<Range<u64>> = Vec::new();
        for (i, f) in f.iter().enumerate().take(z + 1).skip(a) {
            let end = if i == z { f.page + 1 } else { f.end };
            match all.last_mut() {
                Some(r) if end - r.start <= MOST => r.end = end,
                _ => all.push(f.page..end),
            }
        }

        let mut go = |s: &Store| {
            seen(
                s,
                || {
                    s.db.scan_into(&lo, Some(&hi), usize::MAX, &mut buf)
                        .unwrap();
                    buf.len()
                },
                n,
            )
        };
        let own = go(&s);
        show("scan_into, bounded", n, &own);
        assert_eq!(own.reads, all);
        assert_eq!(own.blocks, packed);

        let mut go = |s: &Store| {
            seen(
                s,
                || {
                    s.db.scan_into(&lo, None, n as usize, &mut buf).unwrap();
                    buf.len()
                },
                n,
            )
        };
        let own = go(&s);
        show("scan_into, limit", n, &own);
        assert_eq!(own.blocks, packed);
        if n < 1_000 {
            // The frames it needs at most, with the pages behind them.
            assert_eq!(own.reads, one(limited(&f, a, n)));
        }

        let mut opts = IterOptions::default().lower_bound(&lo).upper_bound(&hi);
        let go = |s: &Store| seen(s, || walk(s, opts, &lo, u64::MAX), n);
        let own = go(&s);
        show("iterator, bounded", n, &own);
        planned("bounded", &own.reads, &want);
        assert_eq!(own.blocks, packed);

        let go = |s: &Store| seen(s, || walk_back(s, opts), n);
        let own = go(&s);
        show("iterator, reverse", n, &own);

        opts.whole_range = true;
        let go = |s: &Store| seen(s, || walk(s, opts, &lo, u64::MAX), n);
        let own = go(&s);
        show("iterator, whole", n, &own);
        assert_eq!(own.reads, all);
        assert_eq!(own.blocks, packed);

        let go = |s: &Store| seen(s, || walk(s, IterOptions::default(), &lo, n), n);
        let own = go(&s);
        show("iterator, unbounded", n, &own);
        assert_eq!(own.blocks, packed);
    }
}

/// About 10 pages behind each frame: those of rows outside the range are left
/// out.
#[test]
fn many_end_values() {
    let s = settled(heavy, 6_000);
    let f = frames_of(&s);
    assert!(
        f.iter()
            .all(|f| f.end_row().is_none() || f.end - f.page >= 10)
    );
    println!("one value in five of 40,000 bytes; reads KiB blocks allocations");
    let mut buf = RangeBuf::new();
    for n in [10, 100, 1_000] {
        let rows = LO..LO + n;
        let (lo, hi) = (key(2 * rows.start), key(2 * rows.end));
        let packed = blocks(&f, rows.clone(), heavy);
        let want = wanted(&f, &rows);
        let span = want[want.len() - 1] + 1 - want[0];
        // A read ends where a value ends: at most 11 pages before the 64th. The
        // first and the last frame may be read on their own.
        let most = span.div_ceil(MOST - 11) + 2;

        let mut go = |s: &Store| {
            seen(
                s,
                || {
                    s.db.scan_into(&lo, Some(&hi), usize::MAX, &mut buf)
                        .unwrap();
                    buf.len()
                },
                n,
            )
        };
        let own = go(&s);
        show("scan_into, bounded", n, &own);
        planned("scan_into", &own.reads, &want);
        assert!(own.reads.len() as u64 <= most, "{most}: {:?}", own.reads);
        assert_eq!(own.blocks, packed);

        let mut go = |s: &Store| {
            seen(
                s,
                || {
                    s.db.scan_into(&lo, None, n as usize, &mut buf).unwrap();
                    buf.len()
                },
                n,
            )
        };
        let own = go(&s);
        show("scan_into, limit", n, &own);
        assert_eq!(own.blocks, packed);

        let mut opts = IterOptions::default().lower_bound(&lo).upper_bound(&hi);
        let go = |s: &Store| seen(s, || walk(s, opts, &lo, u64::MAX), n);
        let own = go(&s);
        show("iterator, bounded", n, &own);
        planned("bounded", &own.reads, &want);
        assert_eq!(own.blocks, packed);

        opts.whole_range = true;
        let go = |s: &Store| seen(s, || walk(s, opts, &lo, u64::MAX), n);
        let own = go(&s);
        show("iterator, whole", n, &own);
        planned("whole", &own.reads, &want);
        assert!(own.reads.len() as u64 <= most, "{most}: {:?}", own.reads);
        assert_eq!(own.blocks, packed);
    }
}

/// Once warm, an iterator asks for no memory, however long it walks, but for a buffer
/// for each value that ends a frame, which it lets go when it moves on; and what it
/// holds is charged and bounded.
#[test]
fn memory_of_an_iterator() {
    // Two buffers of 64 pages, a value of 64 KiB and a small block with the
    // unpacker's room, and the small parts.
    const BOUND: u64 = 2 * MOST * PAGE + (64 << 10) + 4_096 + (16 << 10);
    for (what, len) in [
        ("small", small as fn(u64) -> usize),
        ("mixed", mixed),
        ("heavy", heavy),
    ] {
        let s = Store::new(0);
        fill(&s, 0..6_000, len);
        let s = s.settle();
        s.db.get(&key(0)).unwrap();
        let live = || s.db.memory_usage().metadata.live;
        let (before, heap) = (live(), alloc::held());
        let mut it = s.db.iter(IterOptions::default()).unwrap();
        let pass = |it: &mut DbIter<'_>| {
            let mut most = 0;
            it.seek_to_first().unwrap();
            while it.valid() {
                it.value().unwrap();
                it.next().unwrap();
                most = most.max(live() - before);
            }
            most
        };
        pass(&mut it);
        // The log of the reads is not the iterator's.
        drop(s.reads());
        let (held, charged) = (alloc::held() - heap, live() - before);
        let ((most, _, peak), allocs) = alloc::count(|| alloc::measure(|| pass(&mut it)));
        let reads = s.reads().len();
        println!(
            "{what}: at most {most} B charged; after a pass {charged} B \
             charged, {held} B held; a second pass: {reads} reads, {allocs} allocations, \
             {peak} B more at once"
        );
        assert!(most <= BOUND, "{what}: {most}");
        let f = frames_of(&s);
        let ends = f.iter().filter(|f| f.end_row().is_some()).count();
        assert!(
            allocs < 40 + ends,
            "{what}: {allocs} allocations for 6,000 rows, {ends} end values"
        );
        // The iterator itself is on the heap too, in small parts.
        assert!(
            held <= charged as isize + 4_096,
            "{what}: {held} for {charged}"
        );
    }
}

/// Through the cache: a second pass reads nothing, and a long scan leaves what
/// gets use there.
#[test]
fn a_scan_and_the_cache() {
    let s = Store::new(4 << 20);
    fill(&s, 0..60_000, mixed);
    let s = s.settle();
    let hot: Vec<_> = (0..20u64).map(|i| key(2 * (100 * i + 5))).collect();
    for _ in 0..3 {
        for k in &hot {
            s.db.get(k).unwrap();
        }
    }
    s.reads();
    let mut buf = RangeBuf::new();
    for _ in 0..2 {
        // From a row whose block is unpacked, and so cached: not one of an end value.
        s.db.scan_into(&key(8_002), Some(&key(8_402)), 1_000, &mut buf)
            .unwrap();
        assert_eq!(buf.len(), 200);
    }
    let first = s.reads();
    planned(
        "both",
        &first,
        &first.iter().cloned().flatten().collect::<Vec<_>>(),
    );

    // About 60 MiB through a cache of 4 MiB.
    let (mut at, mut n) = (key(10_000), 0);
    loop {
        s.db.scan_into(&at, None, 1_000, &mut buf).unwrap();
        n += buf.len();
        let Some((k, _)) = buf.get(buf.len().wrapping_sub(1)) else {
            break;
        };
        at = [k, b"\0"].concat();
    }
    assert_eq!(n, 55_000);
    s.reads();
    for k in &hot {
        s.db.get(k).unwrap();
    }
    let lost = s.reads().len();
    println!(
        "{lost} of {} hot keys were read again after a long scan",
        hot.len()
    );
    assert!(lost <= hot.len() / 4, "{lost}");
}

/// Every fifth value is of 20,000 bytes: 2 to 5 pages behind a frame, and small rows
/// between the long values.
fn apart(i: u64) -> usize {
    if i.is_multiple_of(5) { 20_000 } else { 30 }
}

/// Walks all rows and asks for the values `ask` names. After every value, what
/// the iterator holds beyond its charge; the most of it is returned.
fn walk_asking(s: &Store, back: bool, ask: impl Fn(u64) -> bool) -> (Vec<Range<u64>>, isize) {
    let live = || s.db.memory_usage().metadata.live as isize;
    drop(s.reads());
    let (charge, heap) = (live(), alloc::held());
    let mut it = s.db.iter(IterOptions::default()).unwrap();
    if back {
        it.seek_to_last().unwrap();
    } else {
        it.seek_to_first().unwrap();
    }
    let (mut reads, mut over, mut n) = (Vec::new(), 0, 0);
    while it.valid() {
        let row = if back { 2_999 - n } else { n };
        if ask(row) {
            it.value().unwrap();
        }
        // The log of the reads is not the iterator's.
        let own = s.reads();
        let log = own.capacity() * size_of::<Range<u64>>();
        let held = alloc::held() - heap - log as isize - kept(&reads);
        over = over.max(held - (live() - charge));
        reads.extend(own);
        n += 1;
        if back {
            it.prev().unwrap();
        } else {
            it.next().unwrap();
        }
    }
    assert_eq!(n, 3_000);
    (reads, over)
}

fn kept(reads: &Vec<Range<u64>>) -> isize {
    (reads.capacity() * size_of::<Range<u64>>()) as isize
}

/// In reverse the reader asks for an end value when the iterator is at the row
/// before it. The values that come next are read with it all the same, and what
/// is held is charged.
#[test]
fn end_values_in_reverse() {
    let s = settled(apart, 3_000);
    let f = frames_of(&s);
    let long = f.iter().map(|f| f.end - f.page).max().unwrap();
    assert!((5..=7).contains(&long), "{long}");
    // Reads of up to 3, 6, 12, 24 and 48 pages, then as many whole frames as 64
    // hold.
    let most = 5 + f.last().unwrap().end.div_ceil(MOST - long);
    println!("{} frames, at most {most} reads in reverse", f.len());
    type Ask = fn(u64) -> bool;
    let asks: [(&str, Ask); 3] = [
        ("all values", |_| true),
        ("every second end value", |i| i.is_multiple_of(10)),
        ("no value", |_| false),
    ];
    let mut wrong = Vec::new();
    for (what, ask) in asks {
        let [(on, _), (own, over)] = [false, true].map(|back| walk_asking(&s, back, ask));
        println!(
            "{what}: forward {} reads, {} pages; in reverse {} reads, {} pages, {over} B held \
             and not charged",
            on.len(),
            pages(&on),
            own.len(),
            pages(&own)
        );
        // Every page once, and one more for a read that starts in the last page of
        // the one before.
        let all = f.last().unwrap().end + own.len() as u64;
        if own.len() as u64 > most || pages(&own) > all || over > 4_096 {
            wrong.push(what);
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// The same charge where two end values touch, and for one value alone.
#[test]
fn an_end_value_in_reverse_is_charged() {
    let s = Store::new(0);
    fill(&s, 0..3_000, |i| if i % 10 < 2 { 20_000 } else { 30 });
    let s = s.settle();
    s.db.get(&key(0)).unwrap();
    let live = || s.db.memory_usage().metadata.live as isize;
    let mut wrong = Vec::new();
    for row in [1_500, 1_501] {
        drop(s.reads());
        let (charge, heap) = (live(), alloc::held());
        let mut it = s.db.iter(IterOptions::default()).unwrap();
        it.seek_for_prev(&key(2 * row)).unwrap();
        assert_eq!(it.value().unwrap().len(), 20_000);
        drop(s.reads());
        let (held, charged) = (alloc::held() - heap, live() - charge);
        println!("row {row}: {held} B held, {charged} B charged");
        if held > charged + 4_096 {
            wrong.push((row, held, charged));
        }
    }
    let (reads, over) = walk_asking(&s, true, |_| true);
    println!("{} reads, {over} B held and not charged", reads.len());
    assert!(over <= 4_096 && wrong.is_empty(), "{over}, {wrong:?}");
}

/// A walk over all rows, every value asked for: its reads, and the most bytes
/// that were charged at once.
fn walk_all(s: &Store, back: bool) -> (Vec<Range<u64>>, u64) {
    let live = || s.db.memory_usage().metadata.live;
    drop(s.reads());
    let (before, mut most) = (live(), 0);
    let mut it = s.db.iter(IterOptions::default()).unwrap();
    if back {
        it.seek_to_last().unwrap();
    } else {
        it.seek_to_first().unwrap();
    }
    while it.valid() {
        assert!(it.value().is_some());
        most = most.max(live() - before);
        if back {
            it.prev().unwrap();
        } else {
            it.next().unwrap();
        }
    }
    (s.reads(), most)
}

/// In reverse a read ends with the end value of the frame that is needed and takes
/// whole frames before it, so a walk back needs about as many reads as one forward,
/// and no more memory.
#[test]
fn a_reverse_walk_reads_as_seldom_as_a_forward_one() {
    let mut wrong = Vec::new();
    for (what, len, rows) in [
        ("apart", apart as fn(u64) -> usize, 3_000),
        ("heavy", heavy, 3_000),
        ("mixed", mixed, 6_000),
    ] {
        let s = settled(len, rows);
        let f = frames_of(&s);
        let ((on, on_held), (mut back, back_held)) = (walk_all(&s, false), walk_all(&s, true));
        let heads: Vec<_> = f.iter().map(|f| f.page).collect();
        let kind = |r: &&Range<u64>| {
            let n = heads.iter().filter(|p| r.contains(p)).count() as u64;
            (n > 0, r.end - r.start > n)
        };
        let of = |k| back.iter().filter(|r| kind(r) == k).count();
        println!(
            "{what}, {} frames of at most {} pages: forward {} reads, {} pages, {on_held} B; \
             in reverse {} reads ({} of frames alone, {} of values alone, {} of both), {} pages, \
             {back_held} B",
            f.len(),
            f.iter().map(|f| f.end - f.page).max().unwrap(),
            on.len(),
            pages(&on),
            back.len(),
            of((true, false)),
            of((false, true)),
            of((true, true)),
            pages(&back),
        );
        if back.len() > on.len() + 1 || back_held > on_held + 4_096 {
            wrong.push(what);
            continue;
        }
        let want: Vec<_> = (0..f[f.len() - 1].end).collect();
        // A page that two reads share is the last of the one and the first of the
        // other: in the order of the file, as forward.
        back.sort_by_key(|r| r.start);
        planned(what, &back, &want);
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// A walk back that ends after a few rows: from the end of the table, and from
/// the sixth row of a frame.
#[test]
fn a_short_reverse_walk() {
    let s = settled(apart, 3_000);
    let f = frames_of(&s);
    for (what, from) in [("the end", 2_999), ("a frame's start", f[12].first + 5)] {
        for n in [1, 10] {
            let go = |s: &Store| {
                drop(s.reads());
                let mut it = s.db.iter(IterOptions::default()).unwrap();
                it.seek_for_prev(&key(2 * from)).unwrap();
                for i in 0..n {
                    assert_eq!(it.value().unwrap().len(), apart(from - i));
                    if i + 1 < n {
                        it.prev().unwrap();
                    }
                }
                s.reads()
            };
            let own = go(&s);
            println!(
                "{n} rows back from {what}: {} reads, {} pages",
                own.len(),
                pages(&own)
            );
            assert!(own.len() <= 3 && pages(&own) <= GAP, "{own:?}");
        }
    }
}

/// Only keys are asked for in reverse: the pages of end values are read only to get
/// over a gap.
#[test]
fn only_keys_in_reverse() {
    let s = settled(apart, 3_000);
    let f = frames_of(&s);
    let mut it = s.db.iter(IterOptions::default().keys_only()).unwrap();
    it.seek_to_last().unwrap();
    let mut n = 0;
    while it.valid() {
        n += 1;
        it.prev().unwrap();
    }
    assert_eq!(n, 3_000);
    let (mut want, mut most): (Vec<Range<u64>>, _) = (Vec::new(), 3);
    for f in f.iter().rev() {
        match want.last_mut() {
            Some(r) if r.end - f.page <= most && r.start <= f.page + 1 + GAP => r.start = f.page,
            last => {
                most = if last.is_some() {
                    MOST.min(2 * most)
                } else {
                    3
                };
                want.push(f.page..f.page + 1);
            }
        }
    }
    assert_eq!(s.reads(), want);
}

/// Turns within a frame and across frames whose values are read in parts.
#[test]
fn turns_over_end_values() {
    let s = settled(apart, 3_000);
    let mut it = s.db.iter(IterOptions::default()).unwrap();
    it.seek_to_last().unwrap();
    let (mut at, mut asked) = (2_999u64, 0);
    for steps in [
        -400i64, 7, -300, 160, -161, 1, -1, -130, 131, -900, 20, -500,
    ] {
        for _ in 0..steps.abs() {
            if steps < 0 {
                it.prev().unwrap();
                at -= 1;
            } else {
                it.next().unwrap();
                at += 1;
            }
            // Now and then a value is passed.
            if !at.is_multiple_of(3) {
                assert!(it.value().unwrap() == value(at, apart(at)), "row {at}");
                asked += 1;
            }
            assert_eq!(it.key(), Some(&key(2 * at)[..]));
        }
    }
    assert!(asked > 1_000);
}
