//! A damaged or unreadable page of a table under a scan and an
//! iterator: an error that names the table, no wrong row, no row after it.

mod frame_store_util;

use std::ops::Range;
use std::path::Path;

use frame_store_util::*;
use gluon_storage::db::RangeBuf;
use gluon_storage::fs::Fs;
use gluon_storage::{Error, IterOptions};

fn len(i: u64) -> usize {
    match i % 20 {
        3 => 6_000,
        11 => 70_000,
        12 => 0,
        _ => 90,
    }
}

fn is(f: Fault, e: &Error) {
    match f {
        Fault::Damage => {
            assert!(matches!(e, Error::Corruption(_)), "{e}");
            assert!(e.to_string().contains(".gtb"), "names no table: {e}");
        }
        Fault::Fail => assert!(matches!(e, Error::Io(_)), "{e}"),
    }
}

/// Steps through all rows; the error that ended it, if any.
fn walk(s: &Store, rows: &[(Vec<u8>, Vec<u8>)], back: bool, whole: bool) -> Option<Error> {
    let end = key(1_000_000);
    let mut opts = IterOptions::default().upper_bound(&end);
    opts.whole_range = whole;
    let mut it = s.db.iter(opts).unwrap();
    let mut r = if back {
        it.seek_to_last()
    } else {
        it.seek_to_first()
    };
    for i in 0..=rows.len() {
        if let Err(e) = r {
            // Nothing after it, also when asked again.
            assert!(!it.valid() && it.key().is_none() && it.value().is_none());
            it.next().unwrap();
            assert!(!it.valid());
            return Some(e);
        }
        let at = if back {
            rows.len().wrapping_sub(i + 1)
        } else {
            i
        };
        let Some((k, v)) = rows.get(at) else { break };
        assert_eq!(it.key(), Some(&k[..]));
        // `None` for a value that cannot be read: the next step says why.
        let bad = match it.value() {
            Some(got) => {
                assert!(got == &v[..], "a wrong value of row {at}");
                false
            }
            None => true,
        };
        r = if back { it.prev() } else { it.next() };
        assert!(!bad || r.is_err());
    }
    assert!(!it.valid());
    None
}

#[test]
fn every_page() {
    for cache in [0, 8 << 20] {
        let s = Store::new(cache);
        let m = fill(&s, 0..160, len);
        let rows: Vec<_> = m.into_iter().collect();
        let mut s = s.settle();
        let frames = frames_of(&s);
        let end = frames.last().unwrap().end;
        assert!(frames.len() > 2);
        let mut buf = RangeBuf::new();
        for page in 0..end {
            for f in [Fault::Damage, Fault::Fail] {
                let opts = s.opts.clone();
                s = s.reopen(opts);
                // The table is loaded.
                s.db.get(b"a").unwrap();
                s.fault(Some((page, f)));
                let frame = frames.iter().any(|f| f.page == page);
                match s.db.scan_into(b"", None, 1_000, &mut buf) {
                    Err(e) => {
                        is(f, &e);
                        assert!(buf.is_empty(), "rows after an error");
                    }
                    // Zeros after the last value of a frame: nobody's bytes.
                    Ok(()) => {
                        assert!(f == Fault::Damage && !frame, "page {page}");
                        assert_eq!(buf.len(), rows.len());
                        for (i, (k, v)) in rows.iter().enumerate() {
                            assert!(buf.get(i) == Some((&k[..], &v[..])));
                        }
                    }
                }
                for (back, whole) in [(false, false), (false, true), (true, false)] {
                    match walk(&s, &rows, back, whole) {
                        Some(e) => is(f, &e),
                        None => assert!(f == Fault::Damage && !frame, "page {page}"),
                    }
                }
                // The rows of the frames before are still there.
                let ok = frames.iter().take_while(|f| f.end <= page).last();
                if let Some(ok) = ok.filter(|_| f == Fault::Damage) {
                    let n = (ok.first + ok.rows) as usize;
                    s.db.scan_into(b"", Some(&rows[n - 1].0), 1_000, &mut buf)
                        .unwrap();
                    assert_eq!(buf.len(), n - 1);
                }
                s.fault(None);
                s.db.scan_into(b"", None, 1_000, &mut buf).unwrap();
                assert_eq!(buf.len(), rows.len());
            }
        }
    }
}

/// The page of the dictionary of the store's table with the highest number, and its id.
fn newest_dictionary(s: &Store) -> (u64, u64) {
    let dir = Path::new(DIR);
    let names = s.fs.inner.list(dir).unwrap();
    let newest = names.iter().filter(|n| n.ends_with(".gtb")).max().unwrap();
    let file = s.fs.inner.open(&dir.join(newest)).unwrap();
    let mut b = vec![0; PAGE as usize];
    file.read_exact_at(file.len() - PAGE, &mut b).unwrap();
    let id = format::u64_at(&b, 0x900);
    assert_ne!(id, 0, "no dictionary");
    // It lies behind the frames.
    (format::u32_at(&b, 0x38) as u64, id)
}

/// A flush takes the dictionary of the table before it. If that is damaged, it trains its
/// own, and the store goes on; a read that needs the damaged one says so.
#[test]
fn a_flush_after_a_table_with_a_damaged_dictionary() {
    // Rows that repeat 40 texts, few of them twice in a block.
    let row = |i: u64| [value(2 * (i % 40), 300), value(2 * i, 50)].concat();
    for damaged in [false, true] {
        let mut o = options(8 << 20);
        o.memtable_bytes = 16 << 20;
        let s = Store::with(o);
        let flush = |n: Range<u64>| {
            for i in n {
                s.db.put(&key(i), &row(i)).unwrap();
            }
            s.reads();
            s.db.flush().unwrap();
            (s.reads(), newest_dictionary(&s))
        };
        let (_, (page, first)) = flush(0..2_500);
        if damaged {
            s.fault(Some((page, Fault::Damage)));
        }
        let (reads, (_, second)) = flush(2_500..5_000);
        assert!(reads.iter().any(|r| r.contains(&page)), "{reads:?}");
        assert_eq!(second != first, damaged);
        if damaged {
            let e = s.db.get(&key(0)).unwrap_err();
            assert!(matches!(e, Error::Corruption(_)), "{e}");
            s.fault(None);
        }
        let (_, (_, third)) = flush(5_000..7_500);
        assert_eq!(third, second);
        assert!(s.db.background_error().is_none());
        let opts = s.opts.clone();
        let s = s.reopen(opts);
        for i in 0..7_500 {
            assert!(s.db.get(&key(i)).unwrap() == Some(row(i)), "{i}");
        }
    }
}
