//! Slice 029, acceptance 6: `raise_nofile_limit`.
//!
//! The helper raises the `RLIMIT_NOFILE` soft limit to the hard limit,
//! capped on macOS by `kern.maxfilesperproc`, and returns an
//! `io::Result<u64>`. These tests read the limits through a child shell
//! (`ulimit -S -n`, `ulimit -H -n`), which inherits them, so they need no
//! `unsafe`:
//!
//! - In this process, whatever its limit: after the call the soft limit is
//!   at least what it was before, the hard limit is unchanged, and a
//!   second call changes nothing.
//! - In a child started at a soft limit of 256 (a shell lowers it, as
//!   launchd's default would be): the soft limit becomes the target (the
//!   hard limit; on macOS at most `kern.maxfilesperproc`), and the call
//!   returns the soft limit in force.
//!
//! The return value is read as the soft limit after the call; the slice
//! gives only its type (see the report's ambiguity note).

#![cfg(unix)]

use std::env;
use std::process::Command;

const VAR: &str = "GLUON_029_RAISE_CHILD";

fn parse_limit(s: &str) -> Option<u64> {
    let s = s.trim();
    if s == "unlimited" {
        None
    } else {
        Some(s.parse().unwrap_or_else(|_| panic!("ulimit printed {s:?}")))
    }
}

/// (soft, hard), `None` for unlimited.
fn limits() -> (Option<u64>, Option<u64>) {
    let out = Command::new("/bin/sh")
        .args(["-c", "ulimit -S -n; ulimit -H -n"])
        .output()
        .expect("run /bin/sh");
    assert!(out.status.success(), "{out:?}");
    let text = String::from_utf8(out.stdout).unwrap();
    let mut l = text.lines();
    (
        parse_limit(l.next().unwrap()),
        parse_limit(l.next().unwrap()),
    )
}

/// The soft limit the helper aims for: the hard limit, capped on macOS by
/// `kern.maxfilesperproc`. `None` for unlimited.
fn target(hard: Option<u64>) -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let out = Command::new("/usr/sbin/sysctl")
            .args(["-n", "kern.maxfilesperproc"])
            .output()
            .expect("sysctl");
        let cap: u64 = String::from_utf8(out.stdout)
            .unwrap()
            .trim()
            .parse()
            .expect("kern.maxfilesperproc");
        Some(hard.map_or(cap, |h| h.min(cap)))
    }
    #[cfg(not(target_os = "macos"))]
    {
        hard
    }
}

fn at_least(a: Option<u64>, b: Option<u64>) -> bool {
    a.unwrap_or(u64::MAX) >= b.unwrap_or(u64::MAX)
}

#[test]
fn raise_never_lowers_and_is_idempotent() {
    let (soft0, hard0) = limits();
    let r1 = gluon_sys::raise_nofile_limit().expect("raise_nofile_limit");
    let (soft1, hard1) = limits();
    assert!(
        at_least(soft1, soft0),
        "the soft limit fell from {soft0:?} to {soft1:?}"
    );
    assert_eq!(hard1, hard0, "the hard limit changed");
    if let Some(s) = soft1 {
        assert_eq!(r1, s, "returns the soft limit in force");
    }
    let r2 = gluon_sys::raise_nofile_limit().expect("second raise_nofile_limit");
    assert_eq!(limits(), (soft1, hard1), "a second call changed the limits");
    assert_eq!(r2, r1, "a second call returns the same limit");
}

#[test]
fn raise_from_a_low_soft_limit_reaches_the_target() {
    let (_, hard) = limits();
    assert!(
        hard.is_none_or(|h| h >= 256),
        "fixture: hard limit {hard:?} below 256"
    );
    let exe = env::current_exe().unwrap();
    let out = Command::new("/bin/sh")
        .arg("-c")
        .arg("ulimit -S -n 256 || exit 97; exec \"$0\" \"$@\"")
        .arg(exe)
        .args([
            "raise_child",
            "--exact",
            "--include-ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(VAR, "1")
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && text.contains("1 passed"),
        "child failed ({}):\n{text}",
        out.status
    );
}

/// Run by `raise_from_a_low_soft_limit_reaches_the_target` at a soft limit
/// of 256; does nothing otherwise.
#[test]
#[ignore = "child of raise_from_a_low_soft_limit_reaches_the_target"]
fn raise_child() {
    if env::var(VAR).is_err() {
        return;
    }
    let (soft0, hard0) = limits();
    assert_eq!(soft0, Some(256), "the shell set the soft limit");
    let r = gluon_sys::raise_nofile_limit().expect("raise_nofile_limit");
    let (soft1, hard1) = limits();
    assert_eq!(hard1, hard0, "the hard limit changed");
    let want = target(hard0);
    let want = if at_least(want, soft0) { want } else { soft0 };
    assert_eq!(
        soft1,
        want,
        "soft limit after the call (hard {hard0:?}, target {:?})",
        target(hard0)
    );
    if let Some(s) = soft1 {
        assert_eq!(r, s, "returns the soft limit in force");
    }
}
