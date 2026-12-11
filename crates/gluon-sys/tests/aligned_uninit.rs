//! Slice 022, requirement 5 and acceptance 5: aligned buffers that are not
//! zero-filled where their bytes are overwritten anyway.
//!
//! # The API these tests define
//!
//! The slice asks for a copying constructor and a way to allocate a read
//! buffer without zeroing it. The contract chosen here, the smallest one
//! that keeps every uninitialised byte out of reach of safe code:
//!
//! - `AlignedBuf::copy_from(src: &[u8], align) -> io::Result<AlignedBuf>`:
//!   exactly `src.len()` bytes equal to `src`, at an address that is a
//!   multiple of `align`, with `align()` reporting `align`. Errors as
//!   `AlignedBuf::zeroed`: an `align` that is not a power of two, or a
//!   length that rounded up to `align` does not fit an `isize`, is
//!   `InvalidInput`; never a panic. `src` empty is allowed.
//! - `AlignedBuf::for_read(len, align) -> io::Result<ReadBuf>`, same errors.
//!   A `ReadBuf` is filled from the front and does **not** deref to `[u8]`:
//!   - `len()`, `is_empty()`, `align()`, `as_ptr()` (the start address),
//!     `filled()`, and `filled_bytes()`, the initialised prefix
//!     `[0, filled)`;
//!   - `fill_from(&[u8])` copies to `[filled, ..)`; a source that does not
//!     fit is `InvalidInput` and writes nothing;
//!   - `pread(fd, offset)` (unix): one `pread(2)` of `len - filled` bytes
//!     at `offset` into `[filled, len)`, recorded by
//!     `gluon_sys::record_preads` as `gluon_sys::pread` is (length asked
//!     for `len - filled`, address of byte `filled`); returns the count and
//!     advances `filled` by it; an error leaves `filled` unchanged;
//!   - `finish(min) -> io::Result<AlignedBuf>`: fewer than `min` bytes
//!     filled is `UnexpectedEof` and frees the buffer; otherwise the
//!     unfilled tail `[filled, len)` is set to 0 and the same allocation is
//!     returned as an `AlignedBuf` of `len` bytes. `finish(len)` is the
//!     strict fill-or-error form; the uncached `StdFs` needs `finish(need)`
//!     because an aligned read at the end of a file comes back short of the
//!     aligned length.
//!
//! This is the slice's first option ("`for_read(len, align)` with a
//! fill-or-error contract"), widened by `min` so a short read at the end of
//! a file is not an error, and by `fill_from` so the contract can be
//! tested without the OS (and under Miri).
//!
//! # Running
//!
//! Randomised cases: `PROPTEST_CASES` (default 64) seeds, so a Miri run
//! with `PROPTEST_CASES=16` stays small; `GLUON_ALIGNED_SEED=n` replays
//! one. Failure messages name the seed. Tests that call the OS are skipped
//! under Miri.
//!
//! Files live in a fresh `gluon-022-<random>` directory under
//! `GLUON_ALIGNED_TMPDIR` if set, else `$TMPDIR`; the name is random only
//! so that concurrent runs do not collide, and no result depends on it.

use std::io;
use std::path::PathBuf;

use gluon_sys::{AlignedBuf, ReadBuf};

const ALIGNS: [usize; 9] = [1, 2, 8, 64, 512, 4096, 16384, 65536, 1 << 20];
const LENS: [usize; 10] = [0, 1, 7, 511, 512, 4095, 4096, 4097, 8192, 65539];
const BAD_ALIGNS: [usize; 7] = [0, 3, 6, 12, 4097, 3 << 12, usize::MAX];

/// SplitMix64, as `gluon_storage::fs::SimRng` (not a dependency here).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x0022_A11E_D000)
    }
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        ((u128::from(self.next()) * u128::from(n)) >> 64) as u64
    }
    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| self.next() as u8).collect()
    }
}

fn seeds() -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_ALIGNED_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(64u64);
    (0..n).collect()
}

fn pattern(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 31 + i / 251 + 1) as u8).collect()
}

/// Lengths and alignments small enough for Miri.
fn cases() -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    for align in ALIGNS {
        for len in LENS {
            if cfg!(miri) && (len > 8192 || align > 65536) {
                continue;
            }
            v.push((len, align));
        }
    }
    v
}

fn assert_aligned(addr: usize, align: usize, ctx: &str) {
    assert_eq!(addr % align, 0, "{ctx}: address {addr:#x} not aligned");
}

// ---------------------------------------------------------------------------
// copy_from

#[test]
fn copy_from_copies_exactly_at_the_alignment() {
    for (len, align) in cases() {
        let ctx = format!("copy_from len {len}, align {align}");
        let src = pattern(len);
        let mut b = AlignedBuf::copy_from(&src, align).unwrap_or_else(|e| panic!("{ctx}: {e}"));
        assert_eq!(b.len(), len, "{ctx}: length");
        assert_eq!(b.align(), align, "{ctx}: align()");
        assert!(*b == src[..], "{ctx}: bytes differ from the source");
        if len > 0 {
            assert_aligned(b.as_ptr() as usize, align, &ctx);
            assert_ne!(
                b.as_ptr() as usize,
                src.as_ptr() as usize,
                "{ctx}: not a copy"
            );
            // A copy: writing it leaves the source alone.
            b[len - 1] ^= 0xFF;
            assert_ne!(b[len - 1], src[len - 1], "{ctx}: write did not land");
            assert_eq!(src, pattern(len), "{ctx}: the source changed");
        }
        assert_eq!(
            b.as_mut_ptr() as usize,
            b.as_ptr() as usize,
            "{ctx}: deref and deref_mut differ"
        );
    }
}

#[test]
fn copy_from_of_nothing_is_an_empty_buffer() {
    for align in ALIGNS {
        let b = AlignedBuf::copy_from(&[], align).unwrap_or_else(|e| panic!("align {align}: {e}"));
        assert_eq!(b.len(), 0, "align {align}");
        assert!(b.is_empty(), "align {align}");
        assert_eq!(b.align(), align, "align {align}");
        assert!(b.iter().next().is_none(), "align {align}");
    }
}

/// Every byte value, `FF` runs and zero runs come back as they were: the
/// copy is not mixed with any fill.
#[test]
fn copy_from_keeps_every_byte_value() {
    let mut src: Vec<u8> = (0..=255u8).collect();
    src.extend(std::iter::repeat_n(0xFF, 1000));
    src.extend(std::iter::repeat_n(0x00, 1000));
    src.extend((0..=255u8).rev());
    for align in [1, 16, 4096] {
        let b = AlignedBuf::copy_from(&src, align).unwrap();
        assert!(*b == src[..], "align {align}");
    }
}

#[test]
fn copy_from_rejects_a_bad_alignment_without_panicking() {
    let src = pattern(4096);
    for align in BAD_ALIGNS {
        for s in [&src[..], &src[..1], &[][..]] {
            let e = AlignedBuf::copy_from(s, align)
                .expect_err(&format!("align {align}, len {} accepted", s.len()));
            assert_eq!(
                e.kind(),
                io::ErrorKind::InvalidInput,
                "align {align}, len {}",
                s.len()
            );
        }
    }
}

/// A length that rounded up to the alignment overflows `isize` is
/// `InvalidInput`, not a panic or an abort.
#[test]
fn copy_from_rejects_a_length_that_overflows_when_rounded() {
    let align = 1usize << (usize::BITS - 1);
    let e = AlignedBuf::copy_from(&[1, 2, 3], align).expect_err("rounded length overflows isize");
    assert_eq!(e.kind(), io::ErrorKind::InvalidInput);
}

#[test]
fn copy_from_random_sources() {
    for seed in seeds() {
        let mut r = Rng::new(seed);
        let max = if cfg!(miri) { 2000 } else { 70_000 };
        let len = r.below(max) as usize;
        let align = 1usize << r.below(if cfg!(miri) { 13 } else { 17 });
        let src = r.bytes(len);
        let b = AlignedBuf::copy_from(&src, align)
            .unwrap_or_else(|e| panic!("seed {seed} (GLUON_ALIGNED_SEED={seed}): {e}"));
        assert!(
            *b == src[..],
            "seed {seed}: len {len}, align {align}: bytes differ"
        );
        if len > 0 {
            assert_aligned(b.as_ptr() as usize, align, &format!("seed {seed}"));
        }
    }
}

/// Live copies do not overlap, and each is `Send` and `Sync` as before.
#[test]
fn copies_are_disjoint_and_can_move_between_threads() {
    let mut bufs: Vec<AlignedBuf> = (0..32)
        .map(|i| AlignedBuf::copy_from(&vec![i as u8; 100 + i * 13], 64).unwrap())
        .collect();
    for (i, b) in bufs.iter_mut().enumerate() {
        b.fill(!(i as u8));
    }
    for (i, b) in bufs.iter().enumerate() {
        assert!(b.iter().all(|&x| x == !(i as u8)), "buffer {i} overwritten");
    }
    let b = AlignedBuf::copy_from(&pattern(5000), 4096).unwrap();
    let b = std::thread::spawn(move || {
        assert!(*b == pattern(5000)[..]);
        b
    })
    .join()
    .unwrap();
    assert_eq!(b.as_ptr() as usize % 4096, 0);
}

// ---------------------------------------------------------------------------
// for_read and ReadBuf, without the OS

#[test]
fn read_buf_starts_empty_sized_and_aligned() {
    for (len, align) in cases() {
        let ctx = format!("for_read len {len}, align {align}");
        let rb = AlignedBuf::for_read(len, align).unwrap_or_else(|e| panic!("{ctx}: {e}"));
        assert_eq!(rb.len(), len, "{ctx}: len");
        assert_eq!(rb.is_empty(), len == 0, "{ctx}: is_empty");
        assert_eq!(rb.align(), align, "{ctx}: align");
        assert_eq!(rb.filled(), 0, "{ctx}: filled");
        assert!(rb.filled_bytes().is_empty(), "{ctx}: filled_bytes");
        if len > 0 {
            assert_aligned(rb.as_ptr() as usize, align, &ctx);
        }
    }
}

#[test]
fn for_read_rejects_bad_alignment_and_oversized_length() {
    for align in BAD_ALIGNS {
        for len in [0, 1, 4096] {
            let e = AlignedBuf::for_read(len, align)
                .expect_err(&format!("align {align}, len {len} accepted"));
            assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "align {align}");
        }
    }
    for (len, align) in [
        (usize::MAX, 1),
        (usize::MAX, 4096),
        (isize::MAX as usize, 4096),
        (isize::MAX as usize - 100, 4096),
    ] {
        let e = AlignedBuf::for_read(len, align)
            .expect_err(&format!("len {len} at align {align} accepted"));
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "len {len}");
    }
}

/// Filled in chunks and finished strictly: the result is the same
/// allocation, holding the chunks in order.
#[test]
fn fill_from_in_chunks_then_finish_returns_the_same_allocation() {
    for (len, align) in cases() {
        let ctx = format!("len {len}, align {align}");
        let want = pattern(len);
        let mut rb = AlignedBuf::for_read(len, align).unwrap();
        let addr = rb.as_ptr() as usize;
        let mut at = 0;
        let mut step = 1;
        while at < len {
            let end = (at + step).min(len);
            rb.fill_from(&want[at..end])
                .unwrap_or_else(|e| panic!("{ctx}: fill {at}..{end}: {e}"));
            at = end;
            step = step * 3 + 1;
            assert_eq!(rb.filled(), at, "{ctx}: filled");
            assert!(rb.filled_bytes() == &want[..at], "{ctx}: filled_bytes");
        }
        let b = rb
            .finish(len)
            .unwrap_or_else(|e| panic!("{ctx}: finish: {e}"));
        assert_eq!(b.len(), len, "{ctx}");
        assert_eq!(b.align(), align, "{ctx}");
        assert!(*b == want[..], "{ctx}: bytes");
        if len > 0 {
            assert_eq!(b.as_ptr() as usize, addr, "{ctx}: finish copied");
        }
    }
}

#[test]
fn fill_from_past_the_end_is_invalid_input_and_writes_nothing() {
    let mut rb = AlignedBuf::for_read(100, 64).unwrap();
    rb.fill_from(&[7; 97]).unwrap();
    let e = rb.fill_from(&[9; 4]).expect_err("4 bytes into 3 accepted");
    assert_eq!(e.kind(), io::ErrorKind::InvalidInput);
    assert_eq!(rb.filled(), 97, "a failed fill moved `filled`");
    assert!(rb.filled_bytes().iter().all(|&x| x == 7));
    rb.fill_from(&[]).unwrap();
    rb.fill_from(&[8; 3]).unwrap();
    assert_eq!(rb.filled(), 100);
    let e = rb.fill_from(&[1]).expect_err("a byte into a full buffer");
    assert_eq!(e.kind(), io::ErrorKind::InvalidInput);
    let b = rb.finish(100).unwrap();
    assert!(b[..97].iter().all(|&x| x == 7) && b[97..].iter().all(|&x| x == 8));
}

/// Fill-or-error: fewer than `min` bytes is `UnexpectedEof`, `min` above
/// the length included.
#[test]
fn finish_short_of_min_is_unexpected_eof() {
    for (filled, min, len) in [
        (0, 1, 1),
        (0, 4096, 4096),
        (4095, 4096, 4096),
        (100, 101, 8192),
        (8192, 8193, 8192),
        (0, 1, 0),
    ] {
        let ctx = format!("filled {filled}, min {min}, len {len}");
        let mut rb = AlignedBuf::for_read(len, 512).unwrap();
        rb.fill_from(&pattern(filled)).unwrap();
        let e = rb.finish(min).expect_err(&ctx);
        assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "{ctx}");
    }
}

/// A finish that accepts a short fill writes zeros over the unfilled tail:
/// no uninitialised byte reaches safe code.
#[test]
fn finish_zeroes_the_unfilled_tail() {
    for (len, align) in cases() {
        for filled in [0, len / 3, len.saturating_sub(1), len] {
            let ctx = format!("len {len}, align {align}, filled {filled}");
            let want = pattern(filled);
            let mut rb = AlignedBuf::for_read(len, align).unwrap();
            rb.fill_from(&want).unwrap();
            let b = rb.finish(filled).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(b.len(), len, "{ctx}");
            assert!(b[..filled] == want[..], "{ctx}: filled bytes");
            assert!(
                b[filled..].iter().all(|&x| x == 0),
                "{ctx}: the unfilled tail is not zero"
            );
        }
    }
    // `finish(0)` of an untouched buffer: all zeros.
    let b = AlignedBuf::for_read(4096, 4096).unwrap().finish(0).unwrap();
    assert!(b.iter().all(|&x| x == 0));
}

#[test]
fn an_empty_read_buf_finishes_empty() {
    for align in ALIGNS {
        let mut rb = AlignedBuf::for_read(0, align).unwrap();
        rb.fill_from(&[]).unwrap();
        assert_eq!(
            rb.fill_from(&[0]).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        let b = rb.finish(0).unwrap();
        assert!(b.is_empty(), "align {align}");
        assert_eq!(b.align(), align);
    }
}

/// Dropped at any point of a fill, a `ReadBuf` frees its memory (Miri
/// checks for leaks) and does not panic.
#[test]
fn an_unfinished_read_buf_drops_cleanly() {
    for (len, align) in cases() {
        drop(AlignedBuf::for_read(len, align).unwrap());
        let mut rb = AlignedBuf::for_read(len, align).unwrap();
        rb.fill_from(&pattern(len / 2)).unwrap();
        drop(rb);
        let rb = AlignedBuf::for_read(len, align).unwrap();
        assert!(rb.finish(len + 1).is_err());
    }
}

#[test]
fn random_fills_and_finishes() {
    for seed in seeds() {
        let mut r = Rng::new(seed);
        let ctx = format!("seed {seed} (GLUON_ALIGNED_SEED={seed})");
        let max = if cfg!(miri) { 3000 } else { 70_000 };
        let len = r.below(max) as usize;
        let align = 1usize << r.below(if cfg!(miri) { 13 } else { 17 });
        let mut rb = AlignedBuf::for_read(len, align).unwrap_or_else(|e| panic!("{ctx}: {e}"));
        let mut want = Vec::new();
        while want.len() < len && r.below(8) != 0 {
            let n = r.below((len - want.len()) as u64 + 1) as usize;
            let chunk = r.bytes(n);
            rb.fill_from(&chunk)
                .unwrap_or_else(|e| panic!("{ctx}: fill {n}: {e}"));
            want.extend_from_slice(&chunk);
        }
        // An oversized fill fails and changes nothing.
        let over = r.bytes(len - want.len() + 1);
        assert!(rb.fill_from(&over).is_err(), "{ctx}: oversized fill");
        assert_eq!(rb.filled(), want.len(), "{ctx}");
        let min = r.below(len as u64 + 2) as usize;
        match rb.finish(min) {
            Ok(b) => {
                assert!(
                    min <= want.len(),
                    "{ctx}: finish({min}) of {} ok",
                    want.len()
                );
                assert!(b[..want.len()] == want[..], "{ctx}: bytes");
                assert!(b[want.len()..].iter().all(|&x| x == 0), "{ctx}: tail");
                if len > 0 {
                    assert_aligned(b.as_ptr() as usize, align, &ctx);
                }
            }
            Err(e) => {
                assert!(
                    min > want.len(),
                    "{ctx}: finish({min}) of {}: {e}",
                    want.len()
                );
                assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof, "{ctx}");
            }
        }
    }
}

#[test]
fn read_buf_is_send() {
    fn check<T: Send + 'static>() {}
    check::<ReadBuf>();
    let mut rb = AlignedBuf::for_read(8192, 4096).unwrap();
    rb.fill_from(&[5; 10]).unwrap();
    let b = std::thread::spawn(move || {
        let mut rb = rb;
        rb.fill_from(&[6; 8182]).unwrap();
        rb.finish(8192).unwrap()
    })
    .join()
    .unwrap();
    assert!(b[..10].iter().all(|&x| x == 5) && b[10..].iter().all(|&x| x == 6));
}

// ---------------------------------------------------------------------------
// ReadBuf::pread

/// A fresh `$TMPDIR/gluon-022-<random>-<name>` path (under
/// `GLUON_ALIGNED_TMPDIR` if set).
fn scratch(name: &str) -> PathBuf {
    use std::hash::{BuildHasher, Hasher};
    let base = std::env::var_os("GLUON_ALIGNED_TMPDIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u32(std::process::id());
    h.write(name.as_bytes());
    base.join(format!("gluon-022-{:016x}-{name}", h.finish()))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let p = scratch(name);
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

#[cfg(unix)]
mod preads {
    use super::*;
    use gluon_sys::{Pread, record_preads};
    use std::fs::File;
    use std::os::fd::{AsFd, AsRawFd};

    /// A full read, recorded as one `pread` of the whole buffer at its
    /// address.
    #[test]
    #[cfg_attr(miri, ignore = "calls the OS")]
    fn pread_fills_the_buffer_and_is_recorded() {
        let dir = TempDir::new("full");
        let path = dir.0.join("data");
        let data = pattern(3 * 4096 + 5);
        std::fs::write(&path, &data).unwrap();
        let f = File::open(&path).unwrap();
        let mut rb = AlignedBuf::for_read(8192, 4096).unwrap();
        let addr = rb.as_ptr() as usize;
        let (n, recs) = record_preads(|| rb.pread(f.as_fd(), 4096).unwrap());
        assert_eq!(n, 8192);
        assert_eq!(rb.filled(), 8192);
        assert!(rb.filled_bytes() == &data[4096..12288]);
        assert_eq!(
            recs,
            vec![Pread {
                fd: f.as_raw_fd(),
                offset: 4096,
                len: 8192,
                addr,
            }]
        );
        let b = rb.finish(8192).unwrap();
        assert!(b[..] == data[4096..12288]);
        assert_eq!(b.as_ptr() as usize, addr, "finish copied");
    }

    /// A read continues where the fill stopped: the next `pread` asks for
    /// the rest, at the address of byte `filled`.
    #[test]
    #[cfg_attr(miri, ignore = "calls the OS")]
    fn pread_continues_after_filled_bytes() {
        let dir = TempDir::new("cont");
        let path = dir.0.join("data");
        let data = pattern(5 * 4096);
        std::fs::write(&path, &data).unwrap();
        let f = File::open(&path).unwrap();
        let mut rb = AlignedBuf::for_read(3 * 4096, 4096).unwrap();
        let addr = rb.as_ptr() as usize;
        rb.fill_from(&data[4096..8192]).unwrap();
        let (n, recs) = record_preads(|| rb.pread(f.as_fd(), 8192).unwrap());
        assert_eq!(n, 8192);
        assert_eq!(
            recs,
            vec![Pread {
                fd: f.as_raw_fd(),
                offset: 8192,
                len: 8192,
                addr: addr + 4096,
            }]
        );
        let b = rb.finish(3 * 4096).unwrap();
        assert!(b[..] == data[4096..4 * 4096]);
    }

    /// At the end of the file the read comes back short, then empty; the
    /// strict finish fails, a finish at what was read zeroes the rest.
    #[test]
    #[cfg_attr(miri, ignore = "calls the OS")]
    fn a_short_read_at_the_end_of_the_file() {
        let dir = TempDir::new("eof");
        let path = dir.0.join("data");
        let data = pattern(3 * 4096 + 5);
        std::fs::write(&path, &data).unwrap();
        let f = File::open(&path).unwrap();

        let mut rb = AlignedBuf::for_read(8192, 4096).unwrap();
        assert_eq!(rb.pread(f.as_fd(), 8192).unwrap(), 4101);
        assert_eq!(rb.filled(), 4101);
        assert_eq!(rb.pread(f.as_fd(), 8192 + 4101).unwrap(), 0, "at the end");
        assert_eq!(rb.filled(), 4101);
        let e = rb.finish(8192).expect_err("strict finish of a short read");
        assert_eq!(e.kind(), io::ErrorKind::UnexpectedEof);

        let mut rb = AlignedBuf::for_read(8192, 4096).unwrap();
        assert_eq!(rb.pread(f.as_fd(), 8192).unwrap(), 4101);
        let b = rb.finish(4101).unwrap();
        assert!(b[..4101] == data[8192..]);
        assert!(b[4101..].iter().all(|&x| x == 0), "tail past the end");

        let mut rb = AlignedBuf::for_read(4096, 4096).unwrap();
        assert_eq!(rb.pread(f.as_fd(), 20480).unwrap(), 0, "past the end");
        assert_eq!(rb.filled(), 0);
        assert_eq!(
            rb.finish(1).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }

    /// A failed read is an error, leaves `filled` alone, and the buffer can
    /// still only be dropped or finished: nothing unread is exposed.
    #[test]
    #[cfg_attr(miri, ignore = "calls the OS")]
    fn a_failed_read_is_an_error_and_exposes_nothing() {
        let dir = TempDir::new("fail");
        let path = dir.0.join("data");
        std::fs::write(&path, pattern(8192)).unwrap();
        let f = File::open(&path).unwrap();

        // Reading a directory fails (EISDIR).
        let d = File::open(&dir.0).unwrap();
        let mut rb = AlignedBuf::for_read(4096, 4096).unwrap();
        rb.fill_from(&[3; 10]).unwrap();
        assert!(rb.pread(d.as_fd(), 0).is_err(), "pread of a directory");
        assert_eq!(rb.filled(), 10);
        assert!(rb.filled_bytes().iter().all(|&x| x == 3));
        assert_eq!(
            rb.finish(4096).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );

        // An offset beyond `off_t`.
        for off in [u64::MAX, i64::MAX as u64 + 1] {
            let mut rb = AlignedBuf::for_read(16, 8).unwrap();
            assert!(rb.pread(f.as_fd(), off).is_err(), "pread at {off:#x}");
            assert_eq!(rb.filled(), 0);
            drop(rb);
        }

        // A write-only descriptor cannot be read (EBADF).
        let w = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        let mut rb = AlignedBuf::for_read(4096, 4096).unwrap();
        assert!(rb.pread(w.as_fd(), 0).is_err(), "pread of a write-only fd");
        assert_eq!(rb.filled(), 0);
    }

    /// Random reads against the file's bytes, aligned and not, filled by
    /// one or more reads, finished strictly or at the end of the file.
    #[test]
    #[cfg_attr(miri, ignore = "calls the OS")]
    fn random_preads_match_the_file() {
        let dir = TempDir::new("random");
        let path = dir.0.join("data");
        let data = pattern(200_003);
        std::fs::write(&path, &data).unwrap();
        let f = File::open(&path).unwrap();
        for seed in seeds() {
            let mut r = Rng::new(seed);
            let ctx = format!("seed {seed} (GLUON_ALIGNED_SEED={seed})");
            let len = 1 + r.below(70_000) as usize;
            let align = 1usize << (9 + r.below(5));
            let off = r.below(data.len() as u64 + 100);
            let mut rb = AlignedBuf::for_read(len, align).unwrap();
            let pre = (r.below(4) == 0).then(|| r.below(len as u64) as usize);
            let mut pos = off;
            if let Some(p) = pre {
                let end = (off as usize + p).min(data.len());
                let take = end.saturating_sub(off as usize);
                rb.fill_from(&data[off as usize..off as usize + take])
                    .unwrap();
                pos += take as u64;
            }
            while rb.filled() < len {
                let n = rb
                    .pread(f.as_fd(), pos)
                    .unwrap_or_else(|e| panic!("{ctx}: {e}"));
                if n == 0 {
                    break;
                }
                pos += n as u64;
            }
            let avail = (data.len() as u64).saturating_sub(off).min(len as u64) as usize;
            assert_eq!(rb.filled(), avail, "{ctx}: filled");
            let start = off.min(data.len() as u64) as usize;
            assert!(
                rb.filled_bytes() == &data[start..start + avail],
                "{ctx}: bytes"
            );
            let b = rb.finish(avail).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert!(b[..avail] == data[start..start + avail], "{ctx}");
            assert!(b[avail..].iter().all(|&x| x == 0), "{ctx}: tail");
        }
    }
}
