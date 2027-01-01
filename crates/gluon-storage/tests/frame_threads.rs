//! The bytes of a table do not depend on the encoders or the SIMD level.

mod frame_util;

use std::sync::mpsc::channel;
use std::time::Duration;

use frame_util::*;
use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::compress::Codec;
use gluon_storage::error::{Error, Result};
use gluon_storage::key::Kind;
use gluon_storage::page::PageBuf;
use gluon_storage::table::TableBuilder;
use gluon_storage::table_base::sink::{MemSink, PageSink};

#[test]
fn one_and_four_encoders_write_the_same_bytes() {
    let mut rows = Vec::new();
    for i in 0..6000u64 {
        let v = match i % 200 {
            11 => text(i, 1_300_000),
            30..40 => noise(i, 4200 * (i as usize % 7 + 1)),
            50..60 => text(i, 9000 * (i as usize % 9 + 1)),
            n if n % 9 == 0 => noise(i, 600),
            _ => text(i, i as usize * 31 % 700),
        };
        rows.push(row(format!("key{i:08}"), i, v));
    }
    let dict = dictionary();
    let want = build(&rows, Codec::Simdlz, Some(dict.clone()));
    let (t, _) = open(&want);
    frames_of(&want, &rows);
    check_all(&t, &rows);
    for level in SimdLevel::available() {
        for threads in [1, 4] {
            let mut b = TableBuilder::with_threads(
                MemSink::default(),
                options(Codec::Simdlz),
                ID,
                Some(dict.clone()),
                threads,
                Kernels::for_level(level).unwrap(),
            )
            .unwrap();
            fill(&mut b, &rows);
            let (sink, meta) = b.finish().unwrap();
            assert_eq!(meta, want.meta, "{level:?}, {threads} encoders");
            assert!(sink.pages == want.pages, "{level:?}, {threads} encoders");
        }
    }
}

/// Where a block ends follows from how earlier ones packed. The file must not show
/// which encoder packed them, nor when.
#[test]
fn rows_that_pack_unevenly_give_the_same_bytes() {
    let rows: Vec<Row> = (0..40_000u64)
        .map(|i| {
            // Runs that pack to a third, not at all, and in between.
            let v = match i / 700 % 4 {
                0 => text(i, 250 + i as usize % 100),
                1 => noise(i, 200 + i as usize % 200),
                2 if i % 3 == 0 => noise(i, 150),
                _ => text(i, 60 + i as usize * 31 % 600),
            };
            row(format!("key{i:08}"), i, v)
        })
        .collect();
    let want = build(&rows, Codec::Simdlz, None);
    let (t, _) = open(&want);
    frames_of(&want, &rows);
    check_all(&t, &rows);
    for threads in [1, 2, 4, 9] {
        let k = gluon_simd::kernels();
        let (sink, o) = (MemSink::default(), options(Codec::Simdlz));
        let mut b = TableBuilder::with_threads(sink, o, ID, None, threads, k).unwrap();
        fill(&mut b, &rows);
        let (sink, meta) = b.finish().unwrap();
        assert_eq!(meta, want.meta, "{threads} encoders");
        assert!(sink.pages == want.pages, "{threads} encoders");
    }
}

/// Runs `f` on a thread of its own and fails if it does not come back.
fn within(what: String, f: impl FnOnce() + Send + 'static) {
    let (done, wait) = channel();
    let test = std::thread::spawn(move || {
        f();
        done.send(()).unwrap();
    });
    let got = wait.recv_timeout(Duration::from_secs(60));
    assert!(got.is_ok(), "{what}: hangs or fails");
    test.join().unwrap();
}

/// A sink whose write number `.0` fails, and that must not be used after it.
#[derive(Debug)]
struct Fails(Option<usize>);

impl PageSink for Fails {
    fn append(&mut self, p: &PageBuf) -> Result<()> {
        self.append_pages(std::slice::from_ref(p))
    }
    fn append_pages(&mut self, _: &[PageBuf]) -> Result<()> {
        let left = self.0.expect("a write behind a failed one");
        self.0 = left.checked_sub(1);
        match self.0 {
            Some(_) => Ok(()),
            None => Err(Error::InvalidArgument("planted write".into())),
        }
    }
    fn finish(&mut self) -> Result<()> {
        panic!("a sync behind a failed write");
    }
}

fn builder<S: PageSink>(sink: S, threads: usize) -> TableBuilder<S> {
    let o = options(Codec::Simdlz);
    match threads {
        0 => TableBuilder::new(sink, o, ID, None),
        n => {
            let k = gluon_simd::kernels();
            TableBuilder::with_threads(sink, o, ID, None, n, k).unwrap()
        }
    }
}

/// Row `i`; some values are streams.
fn add<S: PageSink>(b: &mut TableBuilder<S>, i: u64) -> Result<()> {
    let len = if i % 300 == 7 { 1_500_000 } else { 6000 };
    b.add(
        format!("k{i:06}").as_bytes(),
        1,
        Kind::Value,
        &noise(i, len),
    )
}

#[test]
fn a_failed_write_ends_the_table() {
    for threads in [0, 1, 4] {
        for nth in [0, 1, 7, 20] {
            within(format!("{threads} encoders, write {nth}"), move || {
                let mut b = builder(Fails(Some(nth)), threads);
                let e = (0..2000).find_map(|i| add(&mut b, i).err());
                let e = e.expect("an error while rows are added");
                assert!(e.to_string().contains("planted write"), "{e}");
                let more = b.add(b"z", 1, Kind::Value, b"");
                assert!(matches!(more, Err(Error::Poisoned)), "{more:?}");
                assert!(matches!(b.finish(), Err(Error::Poisoned)));
            });
        }
    }
}

#[test]
fn a_builder_may_be_dropped_in_the_middle() {
    for threads in [0, 1, 4] {
        within(format!("{threads} encoders"), move || {
            let mut b = builder(MemSink::default(), threads);
            (0..1000).for_each(|i| add(&mut b, i).unwrap());
            drop(b);
        });
    }
}
