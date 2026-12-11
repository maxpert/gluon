//! Slice 015, implementer's tests: the `ReadableFile::read_block` seam the
//! no-copy block path uses (`fs::BlockBuf`).
//!
//! - `BlockBuf::new` rejects a range outside its buffer; `truncate` only
//!   shrinks.
//! - The default `read_block` (every `Fs` but the uncached `StdFs`) reads
//!   exactly the bytes asked for into a buffer of exactly that size, and
//!   reuses a large enough spare.
//! - The uncached `StdFs`'s `read_block` returns the aligned buffer of its
//!   one aligned OS read (`alloc_len` is the aligned size), reuses a spare
//!   that is large and aligned enough without allocating, and refuses one
//!   that is not aligned enough.
//!
//! Files live under `GLUON_ALIGNED_TMPDIR` if set, else
//! `CARGO_TARGET_TMPDIR`.

#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::fs::{BlockBuf, Fs, SimFs, SimRng, StdFs};
use gluon_sys::{AlignedBuf, Alignment, record_preads};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let root = std::env::var_os("GLUON_ALIGNED_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")));
        let p = root.join(format!(
            "gluon-aligned_block_buf-{name}-{}",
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

fn bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut rng = SimRng::new(seed);
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

#[test]
fn block_buf_range_is_checked_and_truncate_only_shrinks() {
    let mut raw = AlignedBuf::zeroed(100, 64).unwrap();
    for (i, b) in raw.iter_mut().enumerate() {
        *b = i as u8;
    }
    let mut b = BlockBuf::new(raw, 10, 20).unwrap();
    assert_eq!(&b[..], &(10u8..30).collect::<Vec<_>>()[..]);
    assert_eq!(b.alloc_len(), 100);
    b.truncate(50);
    assert_eq!(b.len(), 20, "truncate grew the range");
    b.truncate(5);
    assert_eq!(&b[..], &[10, 11, 12, 13, 14]);
    assert_eq!(
        b.alloc_len(),
        100,
        "truncate changes the range, not the buffer"
    );
    let raw = b.into_inner();
    for (start, len) in [
        (0usize, 101usize),
        (100, 1),
        (usize::MAX, 2),
        (1, usize::MAX),
    ] {
        let e = BlockBuf::new(AlignedBuf::zeroed(100, 1).unwrap(), start, len)
            .expect_err(&format!("{start}+{len} accepted"));
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput);
    }
    assert!(BlockBuf::new(raw, 100, 0).is_ok());
}

#[test]
fn default_read_block_is_exact_and_reuses_a_large_enough_spare() {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new("db")).unwrap();
    let path = Path::new("db/0000000000000001.gtb");
    let data = bytes(1, 20_000);
    let mut w = fs.create(path).unwrap();
    w.append(&data).unwrap();
    w.sync().unwrap();
    drop(w);
    let f = fs.open(path).unwrap();

    let b = f.read_block(100, 4112, None).unwrap();
    assert!(b[..] == data[100..4212]);
    assert_eq!(b.alloc_len(), 4112, "a fresh buffer is exactly the read");
    let addr = b.as_ptr() as usize;
    // A spare at least as large is reused: same address.
    let b = f.read_block(5000, 3000, Some(b)).unwrap();
    assert!(b[..] == data[5000..8000]);
    assert_eq!(b.as_ptr() as usize, addr, "spare not reused");
    // A smaller one is not.
    let b = f.read_block(0, 9000, Some(b)).unwrap();
    assert!(b[..] == data[..9000]);
    assert_eq!(b.alloc_len(), 9000);
    // Past the end: an error.
    let e = f.read_block(19_000, 1001, None).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof);
}

#[test]
fn uncached_read_block_keeps_the_aligned_buffer_and_reuses_spares() {
    let dir = TempDir::new("uncached");
    let path = dir.0.join("0000000000000001.gtb");
    let data = bytes(2, 50_000);
    std::fs::write(&path, &data).unwrap();
    let a = Alignment {
        offset: 4096,
        memory: 4096,
    };
    let fs = StdFs::uncached_with_alignment(a).unwrap();
    let f = fs.open(&path).unwrap();

    // [4000, 8300): one read of [0, 12288).
    let (b, recs) = record_preads(|| f.read_block(4000, 4300, None).unwrap());
    assert!(b[..] == data[4000..8300]);
    assert_eq!(b.alloc_len(), 12288, "alloc_len is the aligned size");
    assert_eq!(recs.len(), 1);
    assert_eq!((recs[0].offset, recs[0].len), (0, 12288));
    let addr = recs[0].addr;
    assert_eq!(addr % 4096, 0);

    // A spare large and aligned enough is read into as is.
    let (b, recs) = record_preads(|| f.read_block(8200, 4112, Some(b)).unwrap());
    assert!(b[..] == data[8200..12312]);
    assert_eq!(recs.len(), 1);
    assert_eq!(
        (recs[0].offset, recs[0].len, recs[0].addr),
        (8192, 8192, addr),
        "spare not reused, or the read is not the aligned range"
    );

    // A spare aligned below `memory` is not used.
    let weak = BlockBuf::new(AlignedBuf::zeroed(1 << 16, 8).unwrap(), 0, 0).unwrap();
    let (b, recs) = record_preads(|| f.read_block(8200, 4112, Some(weak)).unwrap());
    assert!(b[..] == data[8200..12312]);
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].addr % 4096, 0, "read into an under-aligned spare");
    assert_eq!(b.alloc_len(), 8192);

    // The last bytes of the file: one read that comes back short.
    let (b, recs) = record_preads(|| f.read_block(49_990, 10, None).unwrap());
    assert!(b[..] == data[49_990..]);
    assert_eq!(recs.len(), 1);
    assert_eq!((recs[0].offset, recs[0].len), (49_152, 4096));

    // Empty and past-the-end reads issue no OS read.
    let (r, recs) = record_preads(|| f.read_block(10, 0, None));
    assert!(r.unwrap().is_empty());
    let (r, recs2) = record_preads(|| f.read_block(49_990, 11, None));
    assert_eq!(r.unwrap_err().kind(), io::ErrorKind::UnexpectedEof);
    assert!(recs.is_empty() && recs2.is_empty(), "{recs:?} {recs2:?}");
}
