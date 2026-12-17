//! `gluon-fsck <dir> [--json] [--memory-budget <bytes>] [--memtable-bytes
//! <bytes>]` (slice 059, spec §2.2): opens the store with
//! `Options::read_only`, runs `Db::verify` and prints the report. Exit codes:
//! 0 clean, 1 problems, 2 the store cannot be opened (the open error is
//! printed to stderr, and with `--json` as `{"error": ...}` on stdout).
//!
//! A read-only open cannot flush, so it refuses a WAL tail whose replay
//! needs more memory than the options give. `--memory-budget` and
//! `--memtable-bytes` set `Options::memory_budget` and
//! `Options::memtable_bytes` for the open (review 1, L1), and the open
//! error of an over-budget replay names them.
//!
//! The read-only open writes nothing (slice 032); neither does `verify`.
//! The JSON is written by hand: no dependency.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use gluon_storage::fs::StdFs;
use gluon_storage::verify::{ProblemKind, VerifyReport};
use gluon_storage::{Db, Error, Options};

const USAGE: &str =
    "usage: gluon-fsck <dir> [--json] [--memory-budget <bytes>] [--memtable-bytes <bytes>]";

/// What the fsck adds to an open error that an over-budget replay causes
/// (the engine's text names `memory_budget` and `memtable_bytes`).
const REPLAY_HINT: &str = "the WAL replay needs more memory than a read-only open has: pass                            --memory-budget <bytes> (and --memtable-bytes <bytes> if needed)";

/// The value after the flag `flag`, as a byte count.
fn bytes_arg(flag: &str, v: Option<std::ffi::OsString>) -> Option<u64> {
    let v = v.and_then(|v| v.into_string().ok());
    match v.as_deref().map(str::parse::<u64>) {
        Some(Ok(n)) => Some(n),
        _ => {
            eprintln!("gluon-fsck: {flag} takes a byte count\n{USAGE}");
            None
        }
    }
}

fn main() -> ExitCode {
    let mut dir: Option<PathBuf> = None;
    let mut json = false;
    let mut memory_budget: Option<u64> = None;
    let mut memtable_bytes: Option<u64> = None;
    let mut args = std::env::args_os().skip(1);
    while let Some(a) = args.next() {
        if a == "--json" {
            json = true;
        } else if a == "--memory-budget" {
            match bytes_arg("--memory-budget", args.next()) {
                Some(n) => memory_budget = Some(n),
                None => return ExitCode::from(2),
            }
        } else if a == "--memtable-bytes" {
            match bytes_arg("--memtable-bytes", args.next()) {
                Some(n) => memtable_bytes = Some(n),
                None => return ExitCode::from(2),
            }
        } else if a == "-h" || a == "--help" {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        } else if dir.is_none() {
            dir = Some(PathBuf::from(a));
        } else {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    }
    let Some(dir) = dir else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let mut opts = Options::default();
    opts.read_only = true;
    if let Some(n) = memory_budget {
        opts.memory_budget = n;
    }
    if let Some(n) = memtable_bytes {
        let Ok(n) = usize::try_from(n) else {
            eprintln!("gluon-fsck: --memtable-bytes {n} is above this machine's address space");
            return ExitCode::from(2);
        };
        opts.memtable_bytes = n;
    }
    let db = match Db::open(Arc::new(StdFs), &dir, opts) {
        Ok(db) => db,
        Err(e) => {
            let mut err = e.to_string();
            if over_budget_replay(&e) {
                err = format!("{err} ({REPLAY_HINT})");
            }
            return cannot(&dir, &err, json);
        }
    };
    let report = match db.verify() {
        Ok(r) => r,
        Err(e) => return cannot(&dir, &e.to_string(), json),
    };
    drop(db);
    if json {
        println!("{}", to_json(&dir, &report));
    } else {
        print!("{}", to_text(&dir, &report));
    }
    if report.is_clean() {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// Whether the open failed because the WAL replay is over what a read-only
/// open may hold (`db.rs`, `Replay::flush_if_over`), or the ledger is
/// otherwise over its budget.
fn over_budget_replay(e: &Error) -> bool {
    match e {
        Error::OverBudget(_) => true,
        Error::InvalidArgument(m) => {
            m.contains("WAL replay") && m.contains("read-only open cannot flush")
        }
        _ => false,
    }
}

/// Exit 2: the store cannot be opened (or verified).
fn cannot(dir: &std::path::Path, err: &str, json: bool) -> ExitCode {
    eprintln!(
        "gluon-fsck: {}: cannot open the store: {err}",
        dir.display()
    );
    if json {
        let mut s = String::from("{\"dir\":");
        push_str(&mut s, &dir.display().to_string());
        s.push_str(",\"error\":");
        push_str(&mut s, err);
        s.push('}');
        println!("{s}");
    }
    ExitCode::from(2)
}

fn kind_name(k: ProblemKind) -> &'static str {
    match k {
        ProblemKind::Missing => "missing",
        ProblemKind::Mismatch => "mismatch",
        ProblemKind::Checksum => "checksum",
        ProblemKind::Structure => "structure",
        ProblemKind::Order => "order",
        ProblemKind::Bounds => "bounds",
        ProblemKind::LevelOverlap => "level_overlap",
        ProblemKind::Wal => "wal",
    }
}

fn to_text(dir: &std::path::Path, r: &VerifyReport) -> String {
    let mut s = String::new();
    let _ = writeln!(s, "gluon-fsck {}", dir.display());
    let _ = writeln!(
        s,
        "tables {} pages {} bytes read {} wal segments {} wal records {}",
        r.tables, r.pages, r.bytes_read, r.wal_segments, r.wal_records
    );
    for n in &r.lost {
        let _ = writeln!(s, "lost: {n}");
    }
    for n in &r.orphans {
        let _ = writeln!(s, "orphan: {n}");
    }
    for p in &r.problems {
        let at = p.offset.map_or(String::new(), |o| format!(" at {o}"));
        let _ = writeln!(
            s,
            "problem: {} {}{at}: {}",
            kind_name(p.kind),
            p.file,
            p.detail
        );
    }
    if r.problems_total > r.problems.len() as u64 {
        let _ = writeln!(
            s,
            "... {} more problems not listed",
            r.problems_total - r.problems.len() as u64
        );
    }
    if r.is_clean() {
        let _ = writeln!(s, "clean");
    } else {
        let _ = writeln!(s, "{} problems", r.problems_total);
    }
    s
}

/// `v` as a JSON string, escaped (RFC 8259 §7).
fn push_str(s: &mut String, v: &str) {
    s.push('"');
    for c in v.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(s, "\\u{:04x}", c as u32);
            }
            c => s.push(c),
        }
    }
    s.push('"');
}

fn push_strs(s: &mut String, vs: &[String]) {
    s.push('[');
    for (i, v) in vs.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        push_str(s, v);
    }
    s.push(']');
}

fn to_json(dir: &std::path::Path, r: &VerifyReport) -> String {
    let mut s = String::from("{\"dir\":");
    push_str(&mut s, &dir.display().to_string());
    let _ = write!(
        s,
        ",\"clean\":{},\"tables\":{},\"pages\":{},\"bytes_read\":{},\"wal_segments\":{},\
         \"wal_records\":{},\"problems_total\":{}",
        r.is_clean(),
        r.tables,
        r.pages,
        r.bytes_read,
        r.wal_segments,
        r.wal_records,
        r.problems_total
    );
    s.push_str(",\"lost\":");
    push_strs(&mut s, &r.lost);
    s.push_str(",\"orphans\":");
    push_strs(&mut s, &r.orphans);
    s.push_str(",\"problems\":[");
    for (i, p) in r.problems.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str("{\"file\":");
        push_str(&mut s, &p.file);
        s.push_str(",\"kind\":");
        push_str(&mut s, kind_name(p.kind));
        match p.offset {
            Some(o) => {
                let _ = write!(s, ",\"offset\":{o}");
            }
            None => s.push_str(",\"offset\":null"),
        }
        s.push_str(",\"detail\":");
        push_str(&mut s, &p.detail);
        s.push('}');
    }
    s.push_str("]}");
    s
}
