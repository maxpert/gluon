//! Slice TST-4: every check of `gluon-soak` fires on a fault planted for it,
//! and none fires without one. Each test runs the real binary on a small
//! store for a few seconds.

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_gluon-soak");

/// A directory of the test's own, removed at its end.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Dir {
        let d = std::env::temp_dir().join(format!("gluon-soak-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        Dir(d)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn soak(cmd: &str, name: &str, args: &str) -> (Option<i32>, String) {
    let dir = Dir::new(&format!("{cmd}-{name}"));
    let Output {
        status,
        stdout,
        stderr,
    } = Command::new(BIN)
        .arg(cmd)
        .arg("--dir")
        .arg(&dir.0)
        .args(["--seed", "42"])
        .args(args.split_whitespace())
        .output()
        .expect("start gluon-soak");
    let out = String::from_utf8_lossy(&stdout).into_owned() + &String::from_utf8_lossy(&stderr);
    if status.code() == Some(1) {
        assert!(
            dir.0.join("store").exists(),
            "a failed run keeps its store\n{out}"
        );
        assert!(
            out.contains("seed 42"),
            "a failed run names its seed\n{out}"
        );
    }
    (status.code(), out)
}

/// Small, quick and without the operator, which most faults do not need.
const RUN: &str = "--live 24M --write-rate 16M --duration 6s --sample 50ms --report 2s \
                   --max-hold 1s --operator-every 1h";

/// The planted fault ends the run with one of `checks`.
fn run_fails(plant: &str, more: &str, checks: &[&str]) {
    let (code, out) = soak("run", plant, &format!("{RUN} {more} --plant {plant}"));
    assert_eq!(code, Some(1), "{plant}\n{out}");
    assert!(
        checks.iter().any(|c| out.contains(&format!("FAILED {c}"))),
        "{plant}: no {checks:?} in\n{out}"
    );
}

#[test]
fn healthy_run_passes_every_check() {
    let (code, out) = soak(
        "run",
        "healthy",
        "--live 24M --write-rate 16M --duration 12s --sample 50ms --report 3s --max-hold 2s \
         --operator-every 500ms",
    );
    assert_eq!(code, Some(0), "{out}");
    let last = out
        .lines()
        .rfind(|l| l.contains("\"reopens\""))
        .expect("a report");
    let v: serde_json::Value = serde_json::from_str(last).expect("a line of JSON");
    for done in [
        "checkpoints",
        "verifies",
        "reopens",
        "keys_checked",
        "flushes",
    ] {
        assert!(v[done].as_u64() > Some(0), "no {done}\n{out}");
    }
}

#[test]
fn wrong_answers_are_found() {
    run_fails("wrong-byte", "", &["wrong value"]);
    run_fails("dropped-write", "", &["stale value", "lost value"]);
    run_fails("dropped-delete", "", &["deleted key came back"]);
    run_fails("unknown-write", "", &["value nobody wrote"]);
}

#[test]
fn broken_views_are_found() {
    run_fails("torn-batch", "", &["torn batch"]);
    run_fails("gap", "", &["gap in a view"]);
    run_fails(
        "moved-snapshot",
        "",
        &["snapshot changed", "value nobody wrote"],
    );
}

#[test]
fn damage_and_failed_background_work_are_found() {
    run_fails("table-bit", "", &["dirty verify"]);
    run_fails("table-bit-read", "", &["corruption"]);
    run_fails("lost-file", "", &["lost files"]);
    run_fails("failed-flush", "", &["background error"]);
    run_fails("checkpoint", "", &["checkpoint differs"]);
}

#[test]
fn slow_writes_and_hangs_are_found() {
    run_fails("slow-write", "--max-wait 1s", &["long write"]);
    run_fails("hang", "--hang 1s", &["hang"]);
}

/// The other comparisons are off: a window of 2 s sways more than one of an
/// hour.
#[test]
fn leaks_over_time_are_found() {
    let only = "--duration 6s --window 2s --max-slowdown 100000";
    run_fails("leaked-memory", only, &["memory growth"]);
    run_fails("leaked-descriptor", only, &["descriptor growth"]);
    run_fails("leaked-thread", only, &["thread growth"]);
    run_fails("leaked-disk", only, &["disk growth"]);
}

#[test]
fn a_store_that_gets_slower_is_found() {
    let only = "--duration 6s --window 2s --max-growth 100000";
    run_fails("slow-reads", only, &["p99 of get"]);
    run_fails("rewriting", only, &["write amplification growth"]);
}

#[test]
fn an_overdrawn_share_and_what_is_left_at_the_end_are_found() {
    run_fails("over-share", "--duration 2s", &["memory share"]);
    run_fails("over-metadata", "--duration 2s", &["memory share"]);
    run_fails("leaked-snapshot", "--duration 2s", &["left behind"]);
    run_fails("leaked-table", "--duration 2s", &["left behind"]);
    run_fails("held-descriptor", "--duration 2s", &["left behind"]);
}

#[test]
fn a_full_disk_stops_the_run_without_a_verdict() {
    let (code, out) = soak("run", "full", &format!("{RUN} --max-disk 100M"));
    assert_eq!(code, Some(3), "{out}");
    let (code, out) = soak("kill", "full", "--live 8M --kills 2 --min-free 100000G");
    assert_eq!(code, Some(3), "{out}");
}

const KILL: &str = "--live 16M --kills 12 --max-delay 800ms";

#[test]
fn healthy_kills_pass() {
    let (code, out) = soak("kill", "healthy", KILL);
    assert_eq!(code, Some(0), "{out}");
}

#[test]
fn broken_promises_to_a_killed_process_are_found() {
    for (plant, check) in [
        ("dropped-ack", "acknowledged write lost"),
        ("half-batch", "torn batch"),
        ("table-bit", "dirty verify"),
        ("lost-checkpoint", "checkpoint differs"),
    ] {
        // The first kill that meets the fault ends it.
        let (code, out) = soak("kill", plant, &format!("{KILL} --kills 80 --plant {plant}"));
        assert_eq!(code, Some(1), "{plant}\n{out}");
        assert!(out.contains(&format!("FAILED {check}")), "{plant}\n{out}");
    }
}

/// Killed itself, the parent leaves no child behind.
#[test]
fn a_child_does_not_outlive_its_parent() {
    let dir = Dir::new("orphan");
    let mut parent = Command::new(BIN)
        .arg("kill")
        .arg("--dir")
        .arg(&dir.0)
        .args("--live 8M --min-delay 30s --max-delay 31s --plant show-child".split(' '))
        .stdout(Stdio::piped())
        .spawn()
        .expect("start gluon-soak");
    let out = BufReader::new(parent.stdout.take().expect("piped"));
    let child = out
        .lines()
        .map_while(Result::ok)
        .find_map(|l| Some(l.strip_prefix("child ")?.to_owned()));
    // Killed before any assertion, so that a failure leaves nothing either.
    let alive = |pid: &str| {
        let ps = Command::new("ps")
            .args(["-o", "command=", "-p", pid])
            .output();
        ps.is_ok_and(|o| String::from_utf8_lossy(&o.stdout).contains("kill-child"))
    };
    let started = child.as_deref().is_some_and(alive);
    parent.kill().expect("kill the parent");
    parent.wait().expect("wait for the parent");
    assert!(started, "no child was seen: {child:?}");
    let end = Instant::now() + Duration::from_secs(5);
    while child.as_deref().is_some_and(alive) {
        assert!(Instant::now() < end, "the child is still there");
        std::thread::sleep(Duration::from_millis(20));
    }
}
