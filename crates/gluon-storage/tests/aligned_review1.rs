//! Edge cases of aligned reads: a file that shrinks, and the range of alignments an override
//! accepts.
//!
//! - A table file that shrinks after it is opened (its length was taken at open) makes an aligned
//!   read come back short of what was asked. The read must then fail with `UnexpectedEof`, never
//!   panic, and must not continue from the unaligned position where the short read stopped: every
//!   OS read stays aligned in offset, length and buffer address. Cut at an unaligned length (the
//!   short count is unaligned, so the read stops after one OS read) and at an aligned one (the read
//!   may continue once, aligned, and finds the end), at several alignments, through a scan and
//!   through point reads.
//! - `StdFs::uncached_with_alignment` rejects an offset or memory alignment below 512 or above 64
//!   KiB, the range `io_alignment` reports, with `InvalidInput`.
//!
//! Files live under `GLUON_ALIGNED_TMPDIR` if set, else
//! `CARGO_TARGET_TMPDIR`.

#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::collections::BTreeMap;
use std::io;
use std::path::PathBuf;

use gluon_storage::Error;
use gluon_storage::fs::{SimRng, StdFs};
use gluon_storage::key::{Kind, MAX_SEQ};
use gluon_storage::testing::{Table, TableBuilder, TableOptions, table_path};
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

fn is_eof(e: &Error) -> bool {
    matches!(e, Error::Io(e) if e.kind() == io::ErrorKind::UnexpectedEof)
}

fn model(seed: u64) -> BTreeMap<Vec<u8>, Vec<u8>> {
    let mut rng = SimRng::new(seed);
    let mut m = BTreeMap::new();
    while m.len() < 1500 {
        let k = format!("key{:08}", rng.below(100_000_000)).into_bytes();
        let v: Vec<u8> = (0..1 + rng.below(200))
            .map(|_| rng.next_u64() as u8)
            .collect();
        m.insert(k, v);
    }
    m
}

/// L1: a read cut short by the file shrinking after open is an
/// `UnexpectedEof` error with every OS read aligned.
#[test]
fn read_cut_short_after_open_is_eof_and_stays_aligned() {
    let dir = TempDir::new("cut");
    let m = model(15);
    let want: Vec<(Vec<u8>, Vec<u8>)> = m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let mut number = 0;
    for a in overrides() {
        let fs = StdFs::uncached_with_alignment(a).unwrap();
        let step = a.offset.max(a.memory) as u64;
        for aligned_cut in [false, true] {
            number += 1;
            let ctx = format!("{a:?}, aligned cut {aligned_cut}");
            let path = table_path(&dir.0, number);
            let opts = TableOptions {
                block_bytes: 4096,
                ..TableOptions::default()
            };
            let mut b = TableBuilder::new(&fs, &path, number, opts).unwrap();
            for (i, (k, v)) in m.iter().enumerate() {
                b.add(k, 1 + i as u64, Kind::Value, v).unwrap();
            }
            let size = b.finish().unwrap().size;
            let t = Table::open(&fs, &path, number).unwrap();

            // Cut inside the data blocks, about halfway.
            let cut = if aligned_cut {
                size / 2 / step * step
            } else {
                size / 2 / a.offset as u64 * a.offset as u64 + a.offset as u64 / 2 + 1
            };
            assert!(
                cut > 0 && cut < size / 2 + a.offset as u64,
                "{ctx}: cut {cut}"
            );
            assert_eq!(
                cut % a.offset as u64 == 0,
                aligned_cut,
                "{ctx}: cut {cut} has the wrong alignment"
            );
            std::fs::OpenOptions::new()
                .write(true)
                .open(&path)
                .unwrap()
                .set_len(cut)
                .unwrap();

            // A scan returns a prefix of the entries, then UnexpectedEof.
            let mut it = t.iter();
            let (r, recs) = record_preads(|| {
                let mut got = Vec::new();
                loop {
                    match it.next() {
                        Ok(Some(e)) => got.push((e.key, e.value)),
                        Ok(None) => return Ok(got),
                        Err(e) => return Err((got, e)),
                    }
                }
            });
            assert_aligned(&recs, a, &format!("{ctx}: scan"));
            match r {
                Ok(got) => panic!("{ctx}: scan of a cut file returned {} entries", got.len()),
                Err((got, e)) => {
                    assert!(is_eof(&e), "{ctx}: scan failed with {e}, not UnexpectedEof");
                    assert!(!got.is_empty(), "{ctx}: the cut is past the first block");
                    assert!(got[..] == want[..got.len()], "{ctx}: scan prefix differs");
                }
            }

            // Point reads: the right value before the cut, UnexpectedEof
            // past it.
            let mut eofs = 0;
            for (k, v) in m.iter().step_by(7) {
                let (r, recs) = record_preads(|| t.get(k, MAX_SEQ));
                let kctx = format!("{ctx}: get {}", String::from_utf8_lossy(k));
                assert_aligned(&recs, a, &kctx);
                assert!(recs.len() <= 2, "{kctx}: {recs:?}");
                match r {
                    Ok(got) => assert_eq!(got.map(|(_, _, v)| v).as_ref(), Some(v), "{kctx}"),
                    Err(e) => {
                        assert!(is_eof(&e), "{kctx}: {e}, not UnexpectedEof");
                        eofs += 1;
                    }
                }
            }
            assert!(eofs > 0, "{ctx}: no point read reached past the cut");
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
