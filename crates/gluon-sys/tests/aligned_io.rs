//! Slice 015 (aligned uncached reads), `gluon-sys` half.
//!
//! - Acceptance 3: `io_alignment` returns powers of two in 512 B..=64 KiB,
//!   for files and directories, and the same value on every call.
//! - `AlignedBuf`: zero-filled, exactly the length asked for, at an address
//!   that is a multiple of its alignment; a bad alignment or an oversized
//!   length is an `InvalidInput` error, never a panic.
//! - `pread` and `record_preads`: the seam the storage tests use to observe
//!   every OS read the uncached `StdFs` issues (acceptance 2). A recorded
//!   call carries the offset, the length asked for and the buffer address;
//!   only the recording thread's calls are recorded.
//!
//! Files live under `GLUON_ALIGNED_TMPDIR` if set, else
//! `CARGO_TARGET_TMPDIR`.

use std::io;
use std::path::PathBuf;

use gluon_sys::{AlignedBuf, Pread, pread, record_preads};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let root = std::env::var_os("GLUON_ALIGNED_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")));
        let p = root.join(format!("gluon-sys-aligned-{name}-{}", std::process::id()));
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

fn pattern(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 31 + i / 251) as u8).collect()
}

// ---------------------------------------------------------------------------
// io_alignment (acceptance 3)

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod detect {
    use super::*;
    use gluon_sys::{Alignment, io_alignment};
    use std::fs::File;
    use std::os::fd::AsFd;

    fn in_range(a: Alignment, what: &str) {
        for (name, v) in [("offset", a.offset), ("memory", a.memory)] {
            assert!(
                v.is_power_of_two(),
                "{what}: {name} alignment {v} is not a power of two ({a:?})"
            );
            assert!(
                (512..=65536).contains(&v),
                "{what}: {name} alignment {v} is outside 512..=65536 ({a:?})"
            );
        }
    }

    /// Files and directories on the test's file system, the system temp
    /// directory and the root: every answer is a power of two in range,
    /// and asking again gives the same answer.
    #[test]
    fn io_alignment_is_a_power_of_two_in_512_to_64k() {
        let dir = TempDir::new("detect");
        let file = dir.0.join("probe.gtb");
        std::fs::write(&file, pattern(10_000)).unwrap();
        let empty = dir.0.join("empty.gtb");
        std::fs::write(&empty, b"").unwrap();
        let mut paths = vec![
            file,
            empty,
            dir.0.clone(),
            std::env::temp_dir(),
            PathBuf::from("/"),
        ];
        if let Ok(exe) = std::env::current_exe() {
            paths.push(exe);
        }
        for p in paths {
            let f = File::open(&p).unwrap_or_else(|e| panic!("open {}: {e}", p.display()));
            let a = io_alignment(f.as_fd());
            in_range(a, &p.display().to_string());
            for _ in 0..3 {
                assert_eq!(
                    io_alignment(f.as_fd()),
                    a,
                    "{}: a second probe differs",
                    p.display()
                );
            }
            let again = File::open(&p).unwrap();
            assert_eq!(
                io_alignment(again.as_fd()),
                a,
                "{}: another descriptor on the same path differs",
                p.display()
            );
        }
    }

    /// macOS derives both values from the file system (`f_bsize`) and the
    /// page size, so a file and its directory, on one file system, agree.
    /// (Linux's `STATX_DIOALIGN` is per file, so a directory may fall
    /// back; not asserted there.)
    #[cfg(target_os = "macos")]
    #[test]
    fn file_and_directory_agree_on_macos() {
        let dir = TempDir::new("agree");
        let file = dir.0.join("0000000000000001.gtb");
        std::fs::write(&file, pattern(4096)).unwrap();
        let f = File::open(&file).unwrap();
        let d = File::open(&dir.0).unwrap();
        assert_eq!(io_alignment(f.as_fd()), io_alignment(d.as_fd()));
    }
}

// ---------------------------------------------------------------------------
// AlignedBuf

const ALIGNS: [usize; 9] = [1, 2, 8, 64, 512, 4096, 16384, 65536, 1 << 20];
const LENS: [usize; 10] = [0, 1, 7, 511, 512, 4095, 4096, 4097, 8192, 65539];

#[test]
fn aligned_buf_is_zeroed_sized_and_aligned() {
    for align in ALIGNS {
        for len in LENS {
            let ctx = format!("len {len}, align {align}");
            let mut b = AlignedBuf::zeroed(len, align).unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(b.len(), len, "{ctx}: length");
            assert_eq!(b.align(), align, "{ctx}: align()");
            assert!(b.iter().all(|&x| x == 0), "{ctx}: not zero-filled");
            if len > 0 {
                let addr = b.as_ptr() as usize;
                assert_eq!(addr % align, 0, "{ctx}: address {addr:#x} not aligned");
            }
            // Writable through `DerefMut`, and reads back.
            let want = pattern(len);
            b.copy_from_slice(&want);
            assert!(*b == want[..], "{ctx}: bytes written did not read back");
            let addr2 = b.as_mut_ptr() as usize;
            assert_eq!(
                addr2,
                b.as_ptr() as usize,
                "{ctx}: deref and deref_mut differ"
            );
        }
    }
}

/// Several live buffers do not overlap: each keeps its own bytes.
#[test]
fn live_aligned_bufs_are_disjoint() {
    let mut bufs: Vec<AlignedBuf> = (0..64)
        .map(|i| AlignedBuf::zeroed(4096 + i * 17, 4096).unwrap())
        .collect();
    for (i, b) in bufs.iter_mut().enumerate() {
        b.fill(i as u8);
    }
    for (i, b) in bufs.iter().enumerate() {
        assert!(
            b.iter().all(|&x| x == i as u8),
            "buffer {i} was overwritten"
        );
    }
}

#[test]
fn aligned_buf_rejects_bad_alignment_and_oversized_length() {
    for align in [0usize, 3, 6, 12, 4097, 3 << 12, usize::MAX] {
        let e = AlignedBuf::zeroed(4096, align).expect_err(&format!("align {align} accepted"));
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "align {align}");
    }
    for (len, align) in [
        (usize::MAX, 1),
        (usize::MAX, 4096),
        (isize::MAX as usize, 4096),
        (isize::MAX as usize - 100, 4096),
    ] {
        let e = AlignedBuf::zeroed(len, align)
            .expect_err(&format!("len {len} at align {align} accepted"));
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "len {len}");
    }
}

#[test]
fn aligned_buf_is_send_and_sync() {
    fn check<T: Send + Sync + 'static>() {}
    check::<AlignedBuf>();
    let mut b = AlignedBuf::zeroed(8192, 4096).unwrap();
    b[100] = 7;
    let b = std::thread::spawn(move || {
        assert_eq!(b[100], 7);
        b
    })
    .join()
    .unwrap();
    assert_eq!(b.as_ptr() as usize % 4096, 0);
}

// ---------------------------------------------------------------------------
// pread and record_preads (the seam for acceptance 2)

#[cfg(unix)]
mod preads {
    use super::*;
    use std::fs::File;
    use std::os::fd::{AsFd, AsRawFd};
    use std::sync::{Arc, Barrier};

    /// Reads at aligned and unaligned positions, including a short read at
    /// the end and a read past it; each call is recorded exactly as asked.
    #[test]
    fn pread_reads_and_is_recorded_as_asked() {
        let dir = TempDir::new("pread");
        let path = dir.0.join("data");
        let data = pattern(3 * 4096 + 5);
        std::fs::write(&path, &data).unwrap();
        let f = File::open(&path).unwrap();
        let fd = f.as_raw_fd();

        let mut a = AlignedBuf::zeroed(8192, 4096).unwrap();
        let mut b = AlignedBuf::zeroed(8192, 4096).unwrap();
        let mut c = AlignedBuf::zeroed(4096, 4096).unwrap();
        let mut v = vec![0u8; 10];
        let (counts, recs) = record_preads(|| {
            [
                pread(f.as_fd(), &mut a, 4096).unwrap(),
                pread(f.as_fd(), &mut b, 8192).unwrap(),
                pread(f.as_fd(), &mut c, 20480).unwrap(),
                pread(f.as_fd(), &mut v, 3).unwrap(),
            ]
        });
        assert_eq!(counts, [8192, 4101, 0, 10], "counts returned");
        assert!(a[..] == data[4096..12288]);
        assert!(b[..4101] == data[8192..]);
        assert!(v[..] == data[3..13]);
        let want = vec![
            Pread {
                fd,
                offset: 4096,
                len: 8192,
                addr: a.as_ptr() as usize,
            },
            Pread {
                fd,
                offset: 8192,
                len: 8192,
                addr: b.as_ptr() as usize,
            },
            Pread {
                fd,
                offset: 20480,
                len: 4096,
                addr: c.as_ptr() as usize,
            },
            Pread {
                fd,
                offset: 3,
                len: 10,
                addr: v.as_ptr() as usize,
            },
        ];
        assert_eq!(recs, want);
    }

    /// Calls outside `record_preads` are not recorded, and a recording
    /// starts empty.
    #[test]
    fn only_calls_inside_the_recording_are_recorded() {
        let dir = TempDir::new("scope");
        let path = dir.0.join("data");
        std::fs::write(&path, pattern(4096)).unwrap();
        let f = File::open(&path).unwrap();
        let mut buf = vec![0u8; 100];
        pread(f.as_fd(), &mut buf, 0).unwrap();
        let (r, recs) = record_preads(|| 42);
        assert_eq!(r, 42);
        assert!(recs.is_empty(), "recorded calls made before: {recs:?}");
        let ((), recs) = record_preads(|| {
            pread(f.as_fd(), &mut buf, 1).unwrap();
        });
        assert_eq!(recs.len(), 1);
        pread(f.as_fd(), &mut buf, 2).unwrap();
        let ((), recs) = record_preads(|| ());
        assert!(recs.is_empty(), "recorded calls made after: {recs:?}");
    }

    /// Another thread's calls, made while this thread records, are not in
    /// this thread's record.
    #[test]
    fn other_threads_are_not_recorded() {
        let dir = TempDir::new("threads");
        let path = dir.0.join("data");
        std::fs::write(&path, pattern(8192)).unwrap();
        let f = Arc::new(File::open(&path).unwrap());
        let start = Arc::new(Barrier::new(2));
        let done = Arc::new(Barrier::new(2));
        let t = {
            let (f, start, done) = (Arc::clone(&f), Arc::clone(&start), Arc::clone(&done));
            std::thread::spawn(move || {
                start.wait();
                let mut buf = vec![0u8; 64];
                for i in 0..50 {
                    pread(f.as_fd(), &mut buf, i * 7).unwrap();
                }
                done.wait();
            })
        };
        let mut mine = vec![0u8; 512];
        let ((), recs) = record_preads(|| {
            start.wait();
            pread(f.as_fd(), &mut mine, 1024).unwrap();
            done.wait();
        });
        t.join().unwrap();
        assert_eq!(
            recs,
            vec![Pread {
                fd: f.as_raw_fd(),
                offset: 1024,
                len: 512,
                addr: mine.as_ptr() as usize,
            }]
        );
    }

    /// An offset that does not fit `off_t` is an error, not a panic.
    #[test]
    fn pread_offset_beyond_off_t_is_an_error() {
        let dir = TempDir::new("huge");
        let path = dir.0.join("data");
        std::fs::write(&path, pattern(100)).unwrap();
        let f = File::open(&path).unwrap();
        let mut buf = vec![0u8; 16];
        for off in [u64::MAX, u64::MAX - 15, i64::MAX as u64 + 1] {
            assert!(
                pread(f.as_fd(), &mut buf, off).is_err(),
                "pread at {off:#x} succeeded"
            );
        }
    }
}
