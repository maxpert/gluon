//! `pread_split`: one read into a head buffer and a `Vec`.
//!
//! - The bytes land where they belong for every shape, with `out` fresh, with
//!   room to spare, and starting at an address that is not aligned.
//! - A read the kernel is asked for is aligned in offset, length and address.
//! - After a short read or an error `out` is empty: no byte that was not read
//!   can be seen, whatever `out` held.
#![cfg(unix)]

use std::fs::File;
use std::io::{ErrorKind, Write};
use std::os::fd::AsFd;
use std::path::PathBuf;

use gluon_sys::{AlignedBuf, Alignment, pread_split, record_preads};

const P: usize = 4096;
const PAGE: Alignment = Alignment {
    offset: P,
    memory: P,
};
const ANY: Alignment = Alignment {
    offset: 1,
    memory: 1,
};

struct Temp(PathBuf, File, Vec<u8>);

impl Temp {
    fn new(test: &str, len: usize) -> Temp {
        let p = std::env::temp_dir().join(format!("gluon-split-{}-{test}", std::process::id()));
        let bytes: Vec<u8> = (0..len).map(|i| (i * 31 + i / 253) as u8).collect();
        File::create(&p).unwrap().write_all(&bytes).unwrap();
        let f = File::open(&p).unwrap();
        Temp(p, f, bytes)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Vectors with other contents, lengths and capacities, for `out`.
fn outs(len: usize) -> Vec<Vec<u8>> {
    vec![
        Vec::new(),
        vec![7; 3],
        vec![7; len + 10],
        Vec::with_capacity(len),
        Vec::with_capacity(len + P),
        Vec::with_capacity(len + 2 * P + 1),
    ]
}

#[test]
fn both_parts_hold_the_files_bytes() {
    let t = Temp::new("bytes", 40 * P);
    for (align, shapes) in [
        (
            PAGE,
            // Small lengths too: an allocator places those off a page.
            vec![
                (0, P, P),
                (P, P, 2 * P),
                (3 * P, 2 * P, 17 * P),
                (P, 0, P),
                (0, P, 0),
            ],
        ),
        (
            ANY,
            vec![
                (0, 1, 1),
                (5, 100, 70_001),
                (P, 0, 33),
                (9, 12, 0),
                (3, 0, 0),
            ],
        ),
    ] {
        for (at, head, len) in shapes {
            for mut out in outs(len) {
                let mut h = AlignedBuf::zeroed(head, P).unwrap();
                let (r, calls) = record_preads(|| {
                    pread_split(t.1.as_fd(), at as u64, &mut h, &mut out, len, align)
                });
                r.unwrap();
                let ctx = format!("{align:?}, {head} + {len} B at {at}");
                assert!(h[..] == t.2[at..at + head], "{ctx}: head");
                assert!(out == t.2[at + head..at + head + len], "{ctx}: out");
                assert!(calls.len() <= 1, "{ctx}: {} reads", calls.len());
                for c in calls {
                    assert_eq!((c.offset, c.len), (at as u64, head + len), "{ctx}");
                    assert!(c.addr.is_multiple_of(align.memory), "{ctx}: address");
                }
            }
        }
    }
}

/// No byte of `out` is there after a range past the end, a bad descriptor, a
/// range that is not aligned, or a length no memory holds.
#[test]
fn a_failed_read_leaves_nothing() {
    let t = Temp::new("fail", 10 * P + 100);
    let wo = std::fs::OpenOptions::new().write(true).open(&t.0).unwrap();
    let huge = 1usize << (usize::BITS - 1);
    for (f, at, len, align, want) in [
        // Ends inside `out`, on a page and off one; ends inside the head; all
        // past the end.
        (&t.1, 0, 10 * P, ANY, ErrorKind::UnexpectedEof),
        (&t.1, P, 12 * P, PAGE, ErrorKind::UnexpectedEof),
        (&t.1, 10 * P, 4 * P, PAGE, ErrorKind::UnexpectedEof),
        (&t.1, 20 * P, P, PAGE, ErrorKind::UnexpectedEof),
        (&t.1, 1, P, PAGE, ErrorKind::InvalidInput),
        (&t.1, 0, P + 1, PAGE, ErrorKind::InvalidInput),
        (&t.1, 0, huge, ANY, ErrorKind::InvalidInput),
    ] {
        for mut out in outs(4 * P) {
            let mut h = AlignedBuf::zeroed(P, P).unwrap();
            let e = pread_split(f.as_fd(), at as u64, &mut h, &mut out, len, align).unwrap_err();
            assert_eq!(e.kind(), want, "{len} B at {at}: {e}");
            assert!(out.is_empty(), "{len} B at {at}: {} B left", out.len());
        }
    }
    // The OS's own error: a descriptor that cannot be read.
    let mut out = vec![7; 2 * P];
    let mut h = AlignedBuf::zeroed(P, P).unwrap();
    let e = pread_split(wo.as_fd(), 0, &mut h, &mut out, P, PAGE).unwrap_err();
    assert!(e.raw_os_error().is_some(), "{e}");
    assert!(out.is_empty());
    // An alignment that is none, and a head off its alignment.
    let odd = Alignment {
        offset: 3,
        memory: P,
    };
    assert!(pread_split(t.1.as_fd(), 0, &mut h, &mut out, P, odd).is_err());
    let mut two = AlignedBuf::zeroed(2 * P, P).unwrap();
    let e = pread_split(t.1.as_fd(), 0, &mut two[1..=P], &mut out, P, PAGE).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::InvalidInput);
}
