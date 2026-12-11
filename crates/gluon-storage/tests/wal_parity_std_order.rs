//! Slice 014 review, L1: `StdFs` keeps appended bytes in order when an
//! append of 1 MiB or more (which goes straight to the kernel) follows bytes
//! still in the user-space buffer. The buffer must be written out first,
//! or the large append lands ahead of it.
//!
//! Checked through both `StdFs` and `StdFs::uncached()`, for a WAL-like and
//! a table file, ending with a `flush` and with a `sync`. Files live under
//! `CARGO_TARGET_TMPDIR`.

use std::path::PathBuf;
use std::sync::Arc;

use gluon_storage::fs::{Fs, StdFs};

/// A fresh directory for one case; removed again when the test passes.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let p = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
            "gluon-wal_parity_order-{name}-{}",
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

fn fs_of(kind: &str) -> Arc<dyn Fs> {
    match kind {
        "std" => Arc::new(StdFs),
        "uncached" => StdFs::uncached(),
        _ => panic!("unknown fs kind {kind}"),
    }
}

/// Small, then large (at or above the 1 MiB buffer), then small: the file
/// holds exactly those bytes, in that order.
#[test]
fn a_large_append_after_buffered_bytes_keeps_the_order() {
    for kind in ["std", "uncached"] {
        for name in ["0000000000000010.log", "0000000000000011.gtb"] {
            for end in ["flush", "sync"] {
                for big_len in [1usize << 20, (1 << 20) + 3, 3 << 20] {
                    let ctx = format!("{kind} {name} {end} big {big_len}");
                    let dir = TempDir::new(&format!("{kind}-{name}-{end}-{big_len}"));
                    let fs = fs_of(kind);
                    let p = dir.0.join(name);
                    let mut f = fs.create(&p).unwrap();
                    let big: Vec<u8> = (0..big_len).map(|i| (i % 251) as u8 + 1).collect();
                    let mut want = b"head: buffered first".to_vec();
                    f.append(&want).unwrap();
                    f.append(&big).unwrap();
                    want.extend_from_slice(&big);
                    f.append(b"tail").unwrap();
                    want.extend_from_slice(b"tail");
                    match end {
                        "flush" => f.flush().unwrap(),
                        _ => f.sync().unwrap(),
                    }
                    assert_eq!(f.len(), want.len() as u64, "{ctx}: len");
                    let got = std::fs::read(&p).unwrap();
                    assert_eq!(got.len(), want.len(), "{ctx}: file length");
                    let first_diff = got.iter().zip(&want).position(|(g, w)| g != w);
                    assert!(
                        first_diff.is_none(),
                        "{ctx}: file bytes differ from the appends, first at offset {first_diff:?}"
                    );
                }
            }
        }
    }
}
