//! `gluon-fsck <dir> [--json] [--memory-budget <bytes>] [--memtable-bytes
//! <bytes>]` (slice 059, spec §2.2): opens the store with
//! `Options::read_only`, runs `Db::verify` and prints the report. Exit codes:
//! 0 clean, 1 problems, 2 the store cannot be opened (the open error is
//! printed to stderr, and with `--json` as `{"error": ...}` on stdout).
//!
//! `gluon-fsck <dir> --repair [--dry-run] [--rebuild-manifest] [--json]`
//! (slice 059c, spec §2.8) calls `gluon_storage::repair::repair` on the
//! closed store and prints its report (`RepairReport::to_json` with
//! `--json`). Exit codes: 0 nothing was lost, 1 the repair succeeded with
//! losses, 2 it failed (the error printed as above). `--memory-budget` and
//! `--memtable-bytes` set the options the repair runs with. The others are
//! the defaults, so the repaired tables are compressed, also those of a
//! store written with compression off (slice RPR-2).
//!
//! A read-only open cannot flush, so it refuses a WAL tail whose replay
//! needs more memory than the options give. `--memory-budget` and
//! `--memtable-bytes` set `Options::memory_budget` and
//! `Options::memtable_bytes` for the open (review 1, L1), and the open
//! error of an over-budget replay names them.
//!
//! The read-only open writes nothing (slice 032); neither does `verify`.
//! The JSON is written by hand: no dependency.
//!
//! IL9 (design 06 §I.5.2): the text prints one line per table, `table
//! <file> ilv|runs key_pages=N value_pages=N shared_pages=N
//! padded_bytes=N map_pages=N`, and a problem line names the first failing
//! rule of an ILV table (`[I5 key_page=0 page=2]`); the JSON gains
//! `table_reports` (one object per table, those keys) and, per problem,
//! `rule`, `key_page` and `page` (`null` when none). No new exit code.
//! Slice CC (§I.5.2): a table line ends `packed_values=N` (the packed
//! values verify decoded) and a rule's brackets name ` slot=N` when it has
//! one (F14, a failed decode); the JSON gains `packed_values` per table
//! report and `slot` per problem.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use gluon_storage::fs::StdFs;
use gluon_storage::repair::{KeyRange, LeftOutReason, RepairOptions, RepairReport, repair};
use gluon_storage::verify::{ProblemKind, Rule, RuleFault, VerifyReport};
use gluon_storage::{Db, Error, Options};

const USAGE: &str = "usage: gluon-fsck <dir> [--json] [--memory-budget <bytes>] [--memtable-bytes \
     <bytes>] [--repair [--dry-run] [--rebuild-manifest]]";

/// Printed after the usage by `--help`.
const HELP: &str = "--repair writes the repaired tables with the default options, so it compresses the \
     values of a store that was written with compression off.";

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
    let (mut do_repair, mut dry_run, mut rebuild) = (false, false, false);
    let mut args = std::env::args_os().skip(1);
    while let Some(a) = args.next() {
        if a == "--json" {
            json = true;
        } else if a == "--repair" {
            do_repair = true;
        } else if a == "--dry-run" {
            dry_run = true;
        } else if a == "--rebuild-manifest" {
            rebuild = true;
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
            println!("{USAGE}\n{HELP}");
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
    if (dry_run || rebuild) && !do_repair {
        eprintln!("gluon-fsck: --dry-run and --rebuild-manifest go with --repair\n{USAGE}");
        return ExitCode::from(2);
    }
    // A check writes no table, so its budget holds no writer's reserve
    // beyond the plain table's (slice FLIP1); a repair writes tables with
    // the default layout and codec. Neither starts a worker thread: the
    // check opens read-only, and `repair` opens no `Db` and encodes on this
    // thread, so the default `Background::Threads` has no effect on it.
    let mut opts = if do_repair {
        Options::default()
    } else {
        Options::legacy_runs()
    };
    opts.read_only = !do_repair;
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
    if do_repair {
        let mut ro = RepairOptions::new(opts);
        ro.dry_run = dry_run;
        ro.rebuild_manifest = rebuild;
        return run_repair(&dir, &ro, json);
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

/// `--repair`: runs the repair and prints its report; exit 0 when nothing
/// was lost, 1 when something was, 2 when the repair failed.
fn run_repair(dir: &std::path::Path, ro: &RepairOptions, json: bool) -> ExitCode {
    match repair(Arc::new(StdFs), dir, ro) {
        Ok(r) => {
            if json {
                println!("{}", r.to_json());
            } else {
                print!("{}", repair_text(dir, &r));
            }
            if r.lost() {
                ExitCode::from(1)
            } else {
                ExitCode::SUCCESS
            }
        }
        Err(e) => {
            eprintln!("gluon-fsck: {}: repair failed: {e}", dir.display());
            if json {
                let mut s = String::from("{\"dir\":");
                push_str(&mut s, &dir.display().to_string());
                s.push_str(",\"error\":");
                push_str(&mut s, &e.to_string());
                s.push('}');
                println!("{s}");
            }
            ExitCode::from(2)
        }
    }
}

/// A key bound for the text report: the bytes when printable, else hex.
fn show_key(k: Option<&[u8]>) -> String {
    match k {
        None => "-".to_string(),
        Some(k) if k.iter().all(|b| b.is_ascii_graphic()) => String::from_utf8_lossy(k).into(),
        Some(k) => k.iter().map(|b| format!("{b:02x}")).collect(),
    }
}

fn show_range(r: &KeyRange) -> String {
    format!(
        "[{}, {}]",
        show_key(r.lower.as_deref()),
        show_key(r.upper.as_deref())
    )
}

fn repair_text(dir: &std::path::Path, r: &RepairReport) -> String {
    let mut s = String::new();
    let _ = writeln!(
        s,
        "gluon-fsck --repair {}{}",
        dir.display(),
        if r.dry_run {
            " (dry run: nothing written)"
        } else {
            ""
        }
    );
    if r.manifest_rebuilt {
        let _ = writeln!(s, "manifest rebuilt from the tables' footers");
    }
    for t in &r.tables {
        let level = t.level.map_or("-".to_string(), |l| format!("L{l}"));
        let _ = writeln!(
            s,
            "table {:016x} {level}: {} entries recovered, {} values lost{}{}",
            t.number,
            t.entries_recovered,
            t.values_lost,
            if t.range_dels_lost {
                ", range tombstones lost"
            } else {
                ""
            },
            t.lost_name
                .as_ref()
                .map_or(String::new(), |n| format!(", moved to lost/{n}"))
        );
        for kr in &t.lost_ranges {
            let _ = writeln!(s, "  key range lost: {}", show_range(kr));
        }
        if t.unreferenced_value_bytes > 0 {
            let _ = writeln!(
                s,
                "  value pages no surviving key page covers: {} bytes",
                t.unreferenced_value_bytes
            );
        }
    }
    let _ = writeln!(
        s,
        "wal: {} records merged, {} bytes lost",
        r.wal.records_merged, r.wal.bytes_lost
    );
    for t in &r.left_out {
        let why = match t.reason {
            LeftOutReason::ForeignStore => "another store's",
            LeftOutReason::UnreadableIdentity => "its identity does not read",
        };
        let _ = writeln!(
            s,
            "left out: {} ({why}){}",
            t.name,
            t.lost_name
                .as_ref()
                .map_or(String::new(), |n| format!(", moved to lost/{n}"))
        );
    }
    for kr in &r.possible_resurrection {
        let _ = writeln!(s, "possible resurrection: {}", show_range(kr));
    }
    for n in &r.not_moved {
        let _ = writeln!(s, "not moved to lost/: {n}");
    }
    if r.leftover_risk {
        let _ = writeln!(
            s,
            "leftover risk: an obsolete table left on disk may bring deleted keys back"
        );
    }
    let _ = writeln!(
        s,
        "outputs: {} tables, last_seq {}",
        r.output_tables.len(),
        r.last_seq
    );
    let _ = writeln!(
        s,
        "{}",
        if r.lost() {
            "lost: yes"
        } else {
            "lost: nothing"
        }
    );
    s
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
        ProblemKind::UnsupportedVersion => "unsupported_version",
        _ => "unknown",
    }
}

/// IL9: a rule's name (`I5`, `M1`, `P3`).
fn rule_name(r: Rule) -> &'static str {
    match r {
        Rule::I1 => "I1",
        Rule::I2 => "I2",
        Rule::I3 => "I3",
        Rule::I4 => "I4",
        Rule::I5 => "I5",
        Rule::I6 => "I6",
        Rule::I7 => "I7",
        Rule::I8 => "I8",
        Rule::M1 => "M1",
        Rule::M2 => "M2",
        Rule::M3 => "M3",
        Rule::M4 => "M4",
        Rule::M5 => "M5",
        Rule::M6 => "M6",
        Rule::M7 => "M7",
        Rule::P1 => "P1",
        Rule::P2 => "P2",
        Rule::P3 => "P3",
        Rule::P4 => "P4",
        Rule::P5 => "P5",
        // Slice CC (C6).
        Rule::F1 => "F1",
        Rule::F2 => "F2",
        Rule::F3 => "F3",
        Rule::F4 => "F4",
        Rule::F5 => "F5",
        Rule::F6 => "F6",
        Rule::F7 => "F7",
        Rule::F8 => "F8",
        Rule::F9 => "F9",
        Rule::F10 => "F10",
        Rule::F11 => "F11",
        Rule::F12 => "F12",
        Rule::F13 => "F13",
        Rule::F14 => "F14",
        Rule::F15 => "F15",
        Rule::F16 => "F16",
        Rule::F17 => "F17",
    }
}

/// IL9: a problem's rule for the text, ` [I5 key_page=0 page=2 count=5]`.
fn rule_text(f: &RuleFault) -> String {
    let mut s = format!(" [{}", rule_name(f.rule));
    for (k, v) in [
        ("key_page", f.key_page),
        ("other_key_page", f.other_key_page),
        ("page", f.page),
        ("count", f.count),
        // Slice CC (§I.5.2): F14's slot, a failed decode's slot.
        ("slot", f.slot.map(u32::from)),
    ] {
        if let Some(v) = v {
            let _ = write!(s, " {k}={v}");
        }
    }
    s.push(']');
    s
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
    for t in &r.table_reports {
        let _ = writeln!(
            s,
            "table {} {} key_pages={} value_pages={} shared_pages={} padded_bytes={} map_pages={} \
             packed_values={}",
            t.file,
            if t.ilv { "ilv" } else { "runs" },
            t.key_pages,
            t.value_pages,
            t.shared_pages,
            t.padded_bytes,
            t.map_pages,
            t.packed_values
        );
    }
    for p in &r.problems {
        let at = p.offset.map_or(String::new(), |o| format!(" at {o}"));
        let rule = p.rule.as_ref().map_or(String::new(), rule_text);
        let _ = writeln!(
            s,
            "problem: {} {}{at}{rule}: {}",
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
        // IL9: the rule, its key page and its page.
        s.push_str(",\"rule\":");
        match &p.rule {
            Some(f) => push_str(&mut s, rule_name(f.rule)),
            None => s.push_str("null"),
        }
        let rf = p.rule.as_ref();
        for (k, v) in [
            ("key_page", rf.and_then(|f| f.key_page)),
            ("other_key_page", rf.and_then(|f| f.other_key_page)),
            ("page", rf.and_then(|f| f.page)),
            ("count", rf.and_then(|f| f.count)),
            ("slot", rf.and_then(|f| f.slot.map(u32::from))),
        ] {
            match v {
                Some(v) => {
                    let _ = write!(s, ",\"{k}\":{v}");
                }
                None => {
                    let _ = write!(s, ",\"{k}\":null");
                }
            }
        }
        s.push('}');
    }
    // IL9 (§I.5.1 item 7): each table's counts.
    s.push_str("],\"table_reports\":[");
    for (i, t) in r.table_reports.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str("{\"file\":");
        push_str(&mut s, &t.file);
        let _ = write!(
            s,
            ",\"ilv\":{},\"key_pages\":{},\"value_pages\":{},\"shared_pages\":{},\
             \"padded_bytes\":{},\"map_pages\":{},\"packed_values\":{}}}",
            t.ilv,
            t.key_pages,
            t.value_pages,
            t.shared_pages,
            t.padded_bytes,
            t.map_pages,
            t.packed_values
        );
    }
    s.push_str("]}");
    s
}
