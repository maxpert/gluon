//! Edge cases of aligned reads: a file that shrinks, and the range of alignments an override
//! accepts.
//!
//! - A table file that shrinks after it is opened (its length was taken at open) makes an aligned
//!   read come back short of what was asked. The read must then fail with `UnexpectedEof`, never
//!   panic, and must not continue from the unaligned position where the short read stopped: every
//!   OS read stays aligned in offset, length and buffer address. Cut at an unaligned length (the
//!   short count is unaligned, so the read stops after one OS read) and at an aligned one (the read
//!   may continue once, aligned, and finds the end), at several alignments.
//! - `StdFs::uncached_with_alignment` rejects an offset or memory alignment below 512 or above 64
//!   KiB, the range `io_alignment` reports, with `InvalidInput`.
//!
//! Files live under `GLUON_ALIGNED_TMPDIR` if set, else
//! `CARGO_TARGET_TMPDIR`.

#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::io;
use std::path::PathBuf;

use gluon_storage::fs::StdFs;
use gluon_sys::{Alignment, Pread, record_preads};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let root = std::env::var_os("GLUON_ALIGNED_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")));
        let p = root.join(format!(
            "gluon-aligned_review1-{name}-{}",
            std::process::id()
        ));
        if p.exists() {
            std::fs::remove_dir_all(&p).unwrap();
        }
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

/// The overrides tried; all at least 4 KiB except 512 B on macOS, where
/// `F_NOCACHE` does not enforce alignment (Linux `O_DIRECT` may).
fn overrides() -> Vec<Alignment> {
    let mut v = vec![
        Alignment {
            offset: 4096,
            memory: 4096,
        },
        Alignment {
            offset: 4096,
            memory: 16384,
        },
        Alignment {
            offset: 16384,
            memory: 4096,
        },
        Alignment {
            offset: 65536,
            memory: 65536,
        },
    ];
    if cfg!(target_os = "macos") {
        v.push(Alignment {
            offset: 512,
            memory: 512,
        });
    }
    v
}

fn assert_aligned(recs: &[Pread], a: Alignment, ctx: &str) {
    for r in recs {
        assert!(
            r.offset % a.offset as u64 == 0 && r.len % a.offset == 0 && r.addr % a.memory == 0,
            "{ctx}: unaligned OS read {r:?} for {a:?}; all reads: {recs:?}"
        );
    }
}

/// L1: a read cut short by the file shrinking after open is an
/// `UnexpectedEof` error with every OS read aligned.
#[test]
fn read_cut_short_after_open_is_eof_and_stays_aligned() {
    let dir = TempDir::new("cut");
    let want: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
    let size = want.len() as u64;
    let mut number = 0;
    for a in overrides() {
        let fs = StdFs::uncached_with_alignment(a).unwrap();
        let step = a.offset.max(a.memory) as u64;
        for aligned_cut in [false, true] {
            number += 1;
            let ctx = format!("{a:?}, aligned cut {aligned_cut}");
            let path = dir.0.join(format!("{number:016x}.gtb"));
            let mut w = fs.create(&path).unwrap();
            w.append(&want).unwrap();
            w.sync().unwrap();
            drop(w);
            let f = fs.open(&path).unwrap();
            assert_eq!(f.len(), size, "{ctx}");
            let cut = if aligned_cut {
                size / 2 / step * step
            } else {
                size / 2 / a.offset as u64 * a.offset as u64 + a.offset as u64 / 2 + 1
            };
            assert!(cut > 0 && cut < size, "{ctx}: cut {cut}");
            assert_eq!(cut % a.offset as u64 == 0, aligned_cut, "{ctx}: cut {cut}");
            let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            file.set_len(cut).unwrap();
            drop(file);

            for (off, len) in [
                (0, 100),
                (cut - 4096, 4096),
                (cut - 1, 1),
                (cut - 1, 2),
                (cut - 5000, 10_000),
                (cut, 1),
                (0, size),
                (size - 1, 1),
            ] {
                let ctx = format!("{ctx}: {len} B at {off}, cut at {cut}");
                let range = off as usize..(off + len) as usize;
                let mut buf = vec![0u8; len as usize];
                let (r, recs) = record_preads(|| f.read_exact_at(off, &mut buf));
                let (block, more) = record_preads(|| f.read_block(off, len as usize, None));
                for recs in [&recs, &more] {
                    assert_aligned(recs, a, &ctx);
                    assert!((1..=2).contains(&recs.len()), "{ctx}: {recs:?}");
                }
                if off + len <= cut {
                    r.unwrap_or_else(|e| panic!("{ctx}: {e}"));
                    assert!(buf == want[range.clone()], "{ctx}");
                    assert!(block.unwrap()[..] == want[range], "{ctx}");
                } else {
                    let eof = Some(io::ErrorKind::UnexpectedEof);
                    assert_eq!(r.err().map(|e| e.kind()), eof, "{ctx}");
                    assert_eq!(block.err().map(|e| e.kind()), eof, "{ctx}: read_block");
                }
            }
        }
    }
}

/// L2: the override is limited to the range `io_alignment` reports.
#[test]
fn override_outside_512_to_64k_is_rejected() {
    let ok = [512usize, 4096, 65536];
    let bad = [1usize, 2, 64, 256, 131_072, 1 << 20, 1 << 40];
    for &good in &ok {
        for &b in &bad {
            for a in [
                Alignment {
                    offset: b,
                    memory: good,
                },
                Alignment {
                    offset: good,
                    memory: b,
                },
            ] {
                let e = StdFs::uncached_with_alignment(a)
                    .map(|_| ())
                    .expect_err(&format!("{a:?} accepted"));
                assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{a:?}");
            }
        }
        for &other in &ok {
            let a = Alignment {
                offset: good,
                memory: other,
            };
            assert!(StdFs::uncached_with_alignment(a).is_ok(), "{a:?} rejected");
        }
    }
}
