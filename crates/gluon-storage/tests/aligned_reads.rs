//! Slice 015 (aligned uncached reads), `Fs` level.
//!
//! - **Acceptance 1, byte equality.** `StdFs::uncached()` and
//!   `StdFs::uncached_with_alignment(a)` return the same bytes as `StdFs`
//!   at every offset and length near alignment boundaries, including reads
//!   that end at the end of the file; a read past the end is
//!   `UnexpectedEof` on every `Fs`.
//! - **Requirement 2, read shape.** Every OS read an uncached
//!   `read_exact_at` issues on a table file is aligned. With an explicit
//!   alignment `a`, a read of `[off, off + len)` (len > 0, inside the file)
//!   is exactly one OS read of `[floor(off, a.offset), ceil(off + len,
//!   a.offset))` into a buffer aligned to `a.memory`, also at the end of
//!   the file (the read comes back short there; it is not retried at an
//!   unaligned offset).
//! - **Acceptance 3, override.** The override is what the reads use, and a
//!   non-power-of-two override is rejected.
//!
//! The seam: OS reads are observed with `gluon_sys::record_preads`, which
//! records every `gluon_sys::pread` the current thread makes. So the
//! uncached `StdFs` must issue its table reads through `gluon_sys::pread`.
//! A read that reaches the OS some other way is not seen, and then the
//! "exactly one OS read" assertions fail.
//!
//! With the detected alignment (`StdFs::uncached()`), the alignment the
//! `Fs` uses is not observable directly. The tests take `A` and `M` from
//! `gluon_sys::io_alignment` on the file and require each read to be
//! `[floor(off, B), ceil(off + len, B))` for one power of two `B` with
//! `A <= B <= 64 KiB`, into a buffer aligned to `M`. That allows detection
//! per directory (on Linux a directory's answer can be coarser than a
//! file's) and rules out anything coarser than the slice allows.
//!
//! Seeds: `GLUON_ALIGNED_SEEDS` (default 4) random extra cases per file;
//! `GLUON_ALIGNED_SEED` replays one. Failure messages name the seed.
//! Files live under `GLUON_ALIGNED_TMPDIR` if set, else
//! `CARGO_TARGET_TMPDIR`.

#![cfg(any(target_os = "macos", target_os = "linux"))]

use std::fs::File;
use std::io;
use std::os::fd::AsFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimRng, StdFs};
use gluon_sys::{Alignment, Pread, io_alignment, record_preads};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let root = std::env::var_os("GLUON_ALIGNED_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")));
        let p = root.join(format!("gluon-aligned_reads-{name}-{}", std::process::id()));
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

fn seeds() -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_ALIGNED_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_ALIGNED_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(4u64);
    (0..n).collect()
}

fn bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut rng = SimRng::new(seed ^ 0xA11E_D000);
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

fn floor(x: u64, a: u64) -> u64 {
    x / a * a
}

fn ceil(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

/// The overrides the tests use. All are at least 4 KiB in both fields, so
/// they also satisfy Linux `O_DIRECT` on any common device.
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
    // `F_NOCACHE` does not enforce alignment, so a 512 B override is safe
    // on macOS. Linux `O_DIRECT` may need more than 512.
    if cfg!(target_os = "macos") {
        v.push(Alignment {
            offset: 512,
            memory: 512,
        });
    }
    v
}

/// How the `Fs` under test is expected to align its reads.
#[derive(Debug, Clone, Copy)]
enum Expect {
    /// An explicit override: exactly this alignment.
    Exact(Alignment),
    /// Detected: at least `io_alignment` of the file, at most 64 KiB.
    Detected(Alignment),
}

/// Checks that `recs`, recorded around one `read_exact_at(off, len)` on a
/// file of `n` bytes, has the shape the slice requires.
fn check_shape(recs: &[Pread], off: u64, len: u64, n: u64, expect: Expect, ctx: &str) {
    let (min_a, mem) = match expect {
        Expect::Exact(a) => (a.offset as u64, a.memory),
        Expect::Detected(a) => (a.offset as u64, a.memory),
    };
    for r in recs {
        assert_eq!(
            r.offset % min_a,
            0,
            "{ctx}: OS read at unaligned offset {} (alignment {min_a}): {recs:?}",
            r.offset
        );
        assert_eq!(
            r.len as u64 % min_a,
            0,
            "{ctx}: OS read of unaligned length {} (alignment {min_a}): {recs:?}",
            r.len
        );
        assert_eq!(
            r.addr % mem,
            0,
            "{ctx}: OS read into a buffer at {:#x}, not aligned to {mem}: {recs:?}",
            r.addr
        );
    }
    let inside = off.checked_add(len).is_some_and(|e| e <= n);
    if len == 0 || !inside {
        // Nothing or a failed read: at most one OS read, aligned (above).
        assert!(recs.len() <= 1, "{ctx}: {} OS reads: {recs:?}", recs.len());
        return;
    }
    assert_eq!(
        recs.len(),
        1,
        "{ctx}: want exactly one OS read, got {recs:?}"
    );
    let r = recs[0];
    let end = off + len;
    match expect {
        Expect::Exact(a) => {
            let a = a.offset as u64;
            assert_eq!(
                (r.offset, r.len as u64),
                (floor(off, a), ceil(end, a) - floor(off, a)),
                "{ctx}: OS read is not [floor(off, {a}), ceil(off + len, {a}))"
            );
        }
        Expect::Detected(_) => {
            let ok = (0..=16)
                .map(|s| 1u64 << s)
                .filter(|&b| b >= min_a && b <= 65536)
                .any(|b| (r.offset, r.len as u64) == (floor(off, b), ceil(end, b) - floor(off, b)));
            assert!(
                ok,
                "{ctx}: OS read [{}, +{}) is not [floor(off, B), ceil(off + len, B)) \
                 for any power of two B in {min_a}..=65536",
                r.offset, r.len
            );
        }
    }
}

/// The read positions for a file of `n` bytes and alignment `a`, each with
/// the seed that drew it (`None` for the fixed ones): every offset at and
/// next to a multiple of `a` (and of 4 KiB), with lengths around `a`, a
/// 4,112-byte block and reads ending at the end of the file; plus random
/// ones for each seed.
fn cases(n: u64, a: u64) -> Vec<(u64, u64, Option<u64>)> {
    let mut offs = vec![0u64, 1, n.saturating_sub(1), n];
    for unit in [a, 4096] {
        let mut b = 0;
        while b <= n + unit {
            for o in [b.wrapping_sub(1), b, b + 1, b + unit / 2] {
                if o <= n + 1 {
                    offs.push(o);
                }
            }
            b += unit;
        }
    }
    let lens = [
        0u64,
        1,
        2,
        a - 1,
        a,
        a + 1,
        2 * a - 1,
        2 * a,
        2 * a + 1,
        4096 - 1,
        4096,
        4112,
        8192 + 1,
    ];
    let mut out = Vec::new();
    for &o in &offs {
        for &l in &lens {
            out.push((o, l));
        }
        // Ending exactly at the end of the file, and one byte past it.
        if o <= n {
            out.push((o, n - o));
            out.push((o, n - o + 1));
        }
    }
    out.sort_unstable();
    out.dedup();
    let mut out: Vec<(u64, u64, Option<u64>)> =
        out.into_iter().map(|(o, l)| (o, l, None)).collect();
    for seed in seeds() {
        let mut rng = SimRng::new(seed.wrapping_mul(0x9E37_79B9) ^ n ^ (a << 32));
        for _ in 0..64 {
            let o = rng.below(n + 1);
            let l = rng.below(n - o + 1);
            out.push((o, l, Some(seed)));
        }
    }
    out
}

/// Reads every case through `fs` and `StdFs`, compares the bytes, and
/// checks the OS reads the uncached read issued.
fn check_file(fs: &dyn Fs, path: &Path, want: &[u8], expect: Expect, ctx: &str) {
    let n = want.len() as u64;
    let a = match expect {
        Expect::Exact(a) | Expect::Detected(a) => a.offset as u64,
    };
    let std_f = StdFs.open(path).unwrap();
    let f = fs.open(path).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    assert_eq!(f.len(), n, "{ctx}: len");
    for (off, len, seed) in cases(n, a) {
        let ctx = match seed {
            Some(s) => format!("{ctx}, seed {s}: read {len} at {off} of {n} B"),
            None => format!("{ctx}: read {len} at {off} of {n} B"),
        };
        let mut got = vec![0xA5u8; len as usize];
        let (r, recs) = record_preads(|| f.read_exact_at(off, &mut got));
        let mut std_buf = vec![0x5Au8; len as usize];
        let std_r = std_f.read_exact_at(off, &mut std_buf);
        if off + len <= n {
            r.unwrap_or_else(|e| panic!("{ctx}: {e}"));
            std_r.unwrap();
            assert!(
                got == want[off as usize..(off + len) as usize],
                "{ctx}: other bytes than the file's"
            );
            assert!(got == std_buf, "{ctx}: other bytes than StdFs");
        } else if len == 0 {
            // An empty read past the end: `StdFs` returns `Ok` without a
            // syscall; the contract ("a short file is `UnexpectedEof`")
            // does not settle it, so either result is accepted.
        } else {
            assert_eq!(
                r.map_err(|e| e.kind()).err(),
                Some(io::ErrorKind::UnexpectedEof),
                "{ctx}: past the end"
            );
            assert_eq!(
                std_r.map_err(|e| e.kind()).err(),
                Some(io::ErrorKind::UnexpectedEof),
                "{ctx}: StdFs past the end"
            );
        }
        check_shape(&recs, off, len, n, expect, &ctx);
    }
}

/// File sizes around the alignment `a`: below it, at it, either side of
/// its multiples, and a 4,112-byte block's worth past one.
fn sizes(a: u64) -> Vec<u64> {
    let mut v = vec![1, 100, a - 1, a, a + 1, 2 * a, 3 * a - 7, 3 * a + 4112];
    v.sort_unstable();
    v.dedup();
    v
}

/// Acceptance 1 and requirement 2 with each explicit alignment.
#[test]
fn override_reads_match_std_and_are_exactly_aligned() {
    let dir = TempDir::new("override");
    for (i, a) in overrides().into_iter().enumerate() {
        let fs = StdFs::uncached_with_alignment(a).unwrap_or_else(|e| panic!("{a:?}: {e}"));
        for (j, n) in sizes(a.offset as u64).into_iter().enumerate() {
            let path = dir.0.join(format!("{:016x}.gtb", 1 + i * 100 + j));
            let data = bytes(n ^ i as u64, n as usize);
            std::fs::write(&path, &data).unwrap();
            let ctx = format!("override {a:?}, {}", path.display());
            check_file(&*fs, &path, &data, Expect::Exact(a), &ctx);
        }
    }
}

/// Acceptance 1 and requirement 2 with the detected alignment.
#[test]
fn detected_reads_match_std_and_are_aligned() {
    let dir = TempDir::new("detected");
    let fs = StdFs::uncached();
    // Probe the file system with a file of its own.
    let probe = dir.0.join("probe.gtb");
    std::fs::write(&probe, b"x").unwrap();
    let a = io_alignment(File::open(&probe).unwrap().as_fd());
    for (j, n) in sizes(a.offset as u64)
        .into_iter()
        .chain([200_003, 65536 * 2 + 1])
        .enumerate()
    {
        let path = dir.0.join(format!("{:016x}.gtb", 1 + j));
        let data = bytes(n, n as usize);
        std::fs::write(&path, &data).unwrap();
        let file_a = io_alignment(File::open(&path).unwrap().as_fd());
        let ctx = format!("detected {file_a:?}, {}", path.display());
        check_file(&*fs, &path, &data, Expect::Detected(file_a), &ctx);
    }
}

/// Files written through the uncached `Fs` (writes are unchanged) read
/// back the same through all three.
#[test]
fn files_written_uncached_read_back_through_every_fs() {
    let dir = TempDir::new("written");
    let a = Alignment {
        offset: 4096,
        memory: 4096,
    };
    let fss: Vec<(&str, Arc<dyn Fs>)> = vec![
        ("std", Arc::new(StdFs)),
        ("uncached", StdFs::uncached()),
        ("override", StdFs::uncached_with_alignment(a).unwrap()),
    ];
    for (i, n) in [4097usize, 3 * 4096 + 123, 65536, 70_001]
        .into_iter()
        .enumerate()
    {
        let data = bytes(77 + i as u64, n);
        for (k, (wname, w)) in fss.iter().enumerate() {
            let path = dir.0.join(format!("{:016x}.gtb", 1000 + i * 10 + k));
            let mut f = w.create(&path).unwrap();
            for c in data.chunks(4095) {
                f.append(c).unwrap();
            }
            f.sync().unwrap();
            drop(f);
            for (rname, r) in &fss {
                let ctx = format!("{n} B written by {wname}, read by {rname}");
                assert!(r.read_all(&path).unwrap() == data, "{ctx}: read_all");
                let f = r.open(&path).unwrap();
                let len = 4112.min(n - 1);
                let mut buf = vec![0u8; len];
                for off in [0usize, 1, 4095, 4096, n - len] {
                    if off + len > n {
                        continue;
                    }
                    f.read_exact_at(off as u64, &mut buf)
                        .unwrap_or_else(|e| panic!("{ctx}: read {len} at {off}: {e}"));
                    assert!(buf == data[off..off + len], "{ctx}: at {off}");
                }
            }
        }
    }
}

/// Offsets near `u64::MAX` are errors, not panics (the rounding must not
/// overflow), on every `Fs`.
#[test]
fn reads_at_huge_offsets_are_errors_not_panics() {
    let dir = TempDir::new("huge");
    let path = dir.0.join("0000000000000001.gtb");
    std::fs::write(&path, bytes(1, 10_000)).unwrap();
    let mut fss: Vec<(String, Arc<dyn Fs>)> = vec![
        ("std".into(), Arc::new(StdFs)),
        ("uncached".into(), StdFs::uncached()),
    ];
    for a in overrides() {
        fss.push((format!("{a:?}"), StdFs::uncached_with_alignment(a).unwrap()));
    }
    for (name, fs) in fss {
        let f = fs.open(&path).unwrap();
        for off in [
            u64::MAX,
            u64::MAX - 1,
            u64::MAX - 4095,
            u64::MAX - 65535,
            i64::MAX as u64,
            i64::MAX as u64 + 1,
            i64::MAX as u64 - 4095,
        ] {
            for len in [1usize, 2, 4096, 4112] {
                let mut buf = vec![0u8; len];
                assert!(
                    f.read_exact_at(off, &mut buf).is_err(),
                    "{name}: read {len} at {off:#x} succeeded"
                );
            }
            // An empty read must not panic; its result is not specified.
            let _ = f.read_exact_at(off, &mut []);
        }
    }
}

/// The override is validated: each field must be a power of two.
#[test]
fn override_rejects_non_powers_of_two() {
    for (offset, memory) in [
        (0usize, 4096usize),
        (4096, 0),
        (3, 4096),
        (4096, 3),
        (4097, 4096),
        (4096, 6144),
        (12288, 12288),
    ] {
        let a = Alignment { offset, memory };
        let e = StdFs::uncached_with_alignment(a)
            .map(|_| ())
            .expect_err(&format!("{a:?} accepted"));
        assert_eq!(e.kind(), io::ErrorKind::InvalidInput, "{a:?}");
    }
    for v in [512usize, 4096, 16384, 65536] {
        let a = Alignment {
            offset: v,
            memory: v,
        };
        assert!(StdFs::uncached_with_alignment(a).is_ok(), "{a:?} rejected");
    }
}

/// Files that are not tables keep the buffered path on the uncached `Fs`;
/// their reads return the same bytes whatever they issue.
#[test]
fn non_table_files_read_the_same() {
    let dir = TempDir::new("other");
    let a = Alignment {
        offset: 16384,
        memory: 16384,
    };
    let fs = StdFs::uncached_with_alignment(a).unwrap();
    for name in ["MANIFEST-000001", "000001.wal", "CURRENT", "other.bin"] {
        let path = dir.0.join(name);
        let data = bytes(name.len() as u64, 20_001);
        std::fs::write(&path, &data).unwrap();
        let f = fs.open(&path).unwrap();
        for (off, len) in [
            (0usize, 1usize),
            (1, 4112),
            (16383, 2),
            (20_000, 1),
            (0, 20_001),
        ] {
            let mut buf = vec![0u8; len];
            f.read_exact_at(off as u64, &mut buf).unwrap();
            assert!(buf == data[off..off + len], "{name}: read {len} at {off}");
        }
        let mut buf = [0u8; 2];
        assert_eq!(
            f.read_exact_at(20_000, &mut buf)
                .map_err(|e| e.kind())
                .err(),
            Some(io::ErrorKind::UnexpectedEof),
            "{name}: past the end"
        );
    }
}
