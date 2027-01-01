//! Point reads: the right version and bytes, and the reads they take.

mod frame_util;

use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use frame_util::*;
use gluon_storage::compress::Codec;
use gluon_storage::error::Result;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::key::Kind;
use gluon_storage::page::PageBuf;
use gluon_storage::table::{Got, Reader, Table, TableBuilder, TableOptions};
use gluon_storage::table_base::sink::{FileSink, MemSink, PageSink};

fn table() -> Vec<Row> {
    (0..4000u64)
        .map(|i| {
            let len = match i % 50 {
                7 => 9000,
                23 => 60_000,
                _ => 300,
            };
            row(format!("key{i:06}"), 100 + i, text(i, len))
        })
        .collect()
}

/// A frame of a table: its first page, its rows, and the pages of the pieces of its
/// end value, the last row.
struct Frame {
    page: usize,
    rows: Range<usize>,
    value: Option<Range<usize>>,
}

/// The frames of the table `b` of `rows`, as the pages have them.
fn layout(b: &Built, rows: &[Row]) -> Vec<Frame> {
    let mut first = 0;
    let of = |f: &frame_util::Frame| {
        let rows = first..first + f.rows.len();
        first = rows.end;
        let value = f.value.as_ref().map(|v| {
            // Behind the value: its list if it is cut, and the next frame.
            let mut end = f.page() * PAGE + v.at;
            let page_end = (f.page() + 1) * PAGE;
            for len in &v.lens {
                end += len + if end + len > page_end { 8 } else { 0 };
            }
            (f.page() * PAGE + v.at) / PAGE..end.div_ceil(PAGE)
        });
        Frame {
            page: f.page(),
            rows,
            value,
        }
    };
    frames_of(b, rows).iter().map(of).collect()
}

/// The frame that `key` leads to.
fn leads_to<'a>(frames: &'a [Frame], rows: &[Row], key: &[u8]) -> Option<&'a Frame> {
    let i = frames.partition_point(|f| rows[f.rows.end - 1].key.as_slice() < key);
    frames.get(i)
}

#[test]
fn a_row_is_one_read_and_an_end_value_is_one_read() {
    let rows = table();
    let b = build(&rows, Codec::Simdlz, Some(dictionary()));
    let (t, mem) = open(&b);
    let layout = layout(&b, &rows);
    let (mut r, mut out) = (Reader::default(), Vec::new());
    let mut most = 0;
    for x in &rows {
        let v = x.value.as_ref().unwrap();
        t.get(&x.key, 1 << 40, &mut r, &mut out).unwrap();
        assert_eq!(&out, v);
        let reads = mem.reads();
        let f = leads_to(&layout, &rows, &x.key).unwrap();
        let last = rows[f.rows.end - 1].key == x.key;
        // An end value: the pages of its pieces, and no other. Else the frame's.
        let pages = f.value.clone().filter(|_| last);
        let pages = pages.unwrap_or(f.page..f.page + 1);
        let len = pages.len() * PAGE;
        assert_eq!(reads, [((pages.start * PAGE) as u64, len)]);
        assert!(len <= v.len() / 2 + 2 * PAGE, "{len} for {}", v.len());
        most = most.max(len);
    }
    println!("a row: 1 read of {PAGE}; an end value: 1 read, 60,000 bytes in {most}");
}

#[test]
fn a_table_written_and_read_through_the_file_system() {
    let sim = SimFs::new();
    let fs: Arc<dyn Fs> = Arc::new(sim);
    let path = Path::new("/t/1.tbl");
    fs.create_dir_all(Path::new("/t")).unwrap();
    let rows = table();
    let sink = FileSink::create(&fs, path).unwrap();
    let mut b = TableBuilder::new(sink, TableOptions::default(), ID, None);
    for x in &rows {
        b.add(&x.key, x.seq, Kind::Value, x.value.as_ref().unwrap())
            .unwrap();
    }
    let (_, meta) = b.finish().unwrap();
    let t = Table::open(fs.open(path).unwrap(), meta.pages, &ID).unwrap();
    check_all(&t, &rows);
}

/// One bit per key: many absent keys pass the filter.
fn weak_filter(rows: &[Row]) -> Built {
    let options = TableOptions {
        filter_millibits_per_key: 1000,
        ..TableOptions::default()
    };
    let mut b = TableBuilder::new(MemSink::default(), options, ID, None);
    fill(&mut b, rows);
    let (sink, meta) = b.finish().unwrap();
    Built {
        pages: sink.pages,
        meta,
    }
}

/// An absent key that passes the filter reads its frame, and nothing else.
#[test]
fn absent_keys_read_nothing_or_one_frame() {
    let rows = table();
    let b = weak_filter(&rows);
    let frames = layout(&b, &rows);
    let (t, mem) = open(&b);
    let (mut r, mut out) = (Reader::default(), vec![1]);
    let (mut none, mut one) = (0, 0);
    for i in 0..4000 {
        let key = format!("key{i:06}x");
        let got = t.get(key.as_bytes(), 1 << 40, &mut r, &mut out);
        assert_eq!(got.unwrap(), Got::Absent);
        assert!(out.is_empty());
        let reads = mem.reads();
        if reads.is_empty() {
            none += 1;
            continue;
        }
        let f = leads_to(&frames, &rows, key.as_bytes()).unwrap();
        assert_eq!(reads, [((f.page * PAGE) as u64, PAGE)], "{key}");
        one += 1;
    }
    println!("absent: {none} without a read, {one} with one");
    assert!(none > 0 && one > 0);
}

#[test]
fn a_part_reads_only_its_blocks() {
    let sizes = [20_000, 200_000, 5 << 20];
    let rows: Vec<Row> = (0..9u64)
        .map(|i| {
            let len = sizes[i as usize / 3];
            let v = match i % 3 {
                0 => text(i, len),
                1 => noise(i, len),
                _ => [text(i, len / 2), noise(i, len - len / 2)].concat(),
            };
            row(format!("k{i}"), i, v)
        })
        .collect();
    let [plain, with] = [None, Some(dictionary())].map(|d| build(&rows, Codec::Simdlz, d));
    for b in [&plain, &with] {
        let (t, mem) = open(b);
        let (mut r, mut out) = (Reader::default(), Vec::new());
        for x in &rows {
            let v = x.value.as_ref().unwrap();
            let n = v.len();
            let whole = Got::Value { seq: x.seq, len: n };
            for part in [
                0..1,
                0..n,
                5..5,
                n..n + 5,
                n - 1..usize::MAX,
                n / 2..n / 2 + 10,
                16_380..16_390,
                16_384..32_768,
                100..19_000,
                n / 3..n / 3 + 100_000,
            ] {
                let got = t.get_part(&x.key, 99, part.clone(), &mut r, &mut out);
                assert_eq!(got.unwrap(), whole, "{part:?} of {n}");
                assert!(out == cut(v, &part), "{part:?} of {n}");
                let reads = mem.reads();
                let bytes: usize = reads.iter().map(|r| r.1).sum();
                let need = part.end.min(n).saturating_sub(part.start);
                if need == 0 {
                    // The note says how long the value is.
                    assert_eq!(reads, [], "{part:?} of {n}");
                } else if need <= 1 << 20 {
                    assert_eq!(reads.len(), 1, "{part:?} of {n}: {reads:?}");
                    // The pages of the pieces it touches, each with its checksum.
                    let pieces = (part.start + need - 1) / 16_384 - part.start / 16_384 + 1;
                    let most = (pieces * (16_384 + 8)).div_ceil(PAGE) + 1;
                    assert!(bytes <= most * PAGE, "{part:?} of {n}: {bytes}");
                }
            }
        }
        let part = 3_000_000..3_000_100;
        t.get_part(b"k7", 99, part, &mut r, &mut out).unwrap();
        println!("100 B of 5 MiB: {:?}", mem.reads());
        t.get(b"k7", 99, &mut r, &mut out).unwrap();
        println!("5 MiB: {} reads", mem.reads().len());
    }
}

#[test]
fn a_snapshot_never_gets_a_newer_end_value() {
    let rows = [
        row("a", 10, noise(1, 9000)),
        row("a", 5, noise(2, 9000)),
        row("a", 2, "small"),
        tomb("b", 20),
        row("b", 8, noise(3, 70_000)),
        row("c", 30, "new and small"),
        row("c", 9, noise(4, 5000)),
    ];
    let b = build(&rows, Codec::Simdlz, None);
    let (t, mem) = open(&b);
    let (mut r, mut out) = (Reader::default(), Vec::new());
    for key in ["a", "b", "c"] {
        for snapshot in 0..40 {
            let got = t.get(key.as_bytes(), snapshot, &mut r, &mut out).unwrap();
            let (want, value) = answer(&rows, key.as_bytes(), snapshot);
            assert_eq!((got, &out), (want, &value), "{key} at {snapshot}");
        }
    }
    mem.reads();
    // The tombstone is found in the frame alone.
    t.get(b"b", 99, &mut r, &mut out).unwrap();
    let frames = layout(&b, &rows);
    let f = frames.iter().find(|f| f.rows.contains(&3)).unwrap();
    assert_eq!(mem.reads(), [((f.page * PAGE) as u64, PAGE)]);
    // A newer version of the key is no reason for a read more.
    t.get(b"a", 7, &mut r, &mut out).unwrap();
    assert!(mem.reads().len() <= 2);
}

/// A file sink that says it is done without a sync.
#[derive(Debug)]
struct NoSync(FileSink);

impl PageSink for NoSync {
    fn append(&mut self, p: &PageBuf) -> Result<()> {
        self.0.append(p)
    }
    fn append_pages(&mut self, p: &[PageBuf]) -> Result<()> {
        self.0.append_pages(p)
    }
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}

#[test]
fn the_file_is_synced_before_finish_returns() {
    fn write<S: PageSink>(rows: &[Row], sink: S) -> u32 {
        let mut b = TableBuilder::new(sink, TableOptions::default(), ID, None);
        for x in rows {
            b.add(&x.key, x.seq, Kind::Value, x.value.as_ref().unwrap())
                .unwrap();
        }
        b.finish().unwrap().1.pages
    }
    let rows = &table()[..300];
    let (dir, path) = (Path::new("/t"), Path::new("/t/1.tbl"));
    for synced in [true, false] {
        let sim = SimFs::new();
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        fs.create_dir_all(dir).unwrap();
        fs.sync_dir(Path::new("/")).unwrap();
        let sink = FileSink::create(&fs, path).unwrap();
        let pages = if synced {
            write(rows, sink)
        } else {
            write(rows, NoSync(sink))
        };
        fs.sync_dir(dir).unwrap();
        let whole = u64::from(pages) * PAGE as u64;
        assert_eq!(sim.synced_len(path) == Some(whole), synced);
        if !synced {
            // What a power loss leaves of it is chance.
            continue;
        }
        // The power goes right after `finish`.
        let after = sim.crash(CrashKind::PowerLoss, &mut SimRng::new(7));
        let t = Table::open(after.open(path).unwrap(), pages, &ID).unwrap();
        check_all(&t, rows);
    }
}
