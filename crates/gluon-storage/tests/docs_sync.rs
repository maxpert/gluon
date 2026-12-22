//! Slice DOC1 (design 06 §I.6 "User documentation", §I.7, §I.8): the user
//! documents stay in step with the code.
//!
//! The two documents are `COMPRESSION.md` at the repository root and the
//! "Settings" section of `README.md`. Four checks, each a test on the real
//! files (red until the documents exist) and each backed by a checker that
//! has its own self-tests on synthetic markdown (green from the start).
//! The checkers are plain functions in this file; no engine stub is needed.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test docs_sync`.
//!
//! # 1. The defaults table
//!
//! `COMPRESSION.md` (anywhere) and the README's Settings section (a heading
//! line `## Settings`, or any level, up to the next heading of the same or
//! a higher level) each hold **exactly one** markdown table whose header
//! row has the columns `Option`, `Default` and `Range` (case-insensitive,
//! in any order, other columns allowed, e.g. "Evidence for the default").
//! A cell never contains `|`.
//!
//! One row per option of §I.6, in the first column the name in backticks
//! exactly as below (rows for other options are allowed and ignored):
//!
//! | Option | Kind |
//! |---|---|
//! | `value_layout` | layout |
//! | `interleave_get_pages`, `inline_value_max`, `old_version_inline_max`, `key_page_share`, `compression.min_value_bytes`, `compression.threads`, `compression.decoder_contexts` | integer |
//! | `lean_pages` | bool |
//! | `compression.codec` | codec |
//! | `compression.bottommost_codec` | optional codec |
//!
//! A **cell's value** is its first backtick span, or the whole cell when it
//! has none (so `` `None` (= same as `codec`) `` reads as `None`).
//!
//! **Default column.** It must equal `Options::default()`, read from the
//! code at test time (so FLIP1 changes the documents and the code together
//! and this file not at all):
//!
//! - integer: the number, with `,` or `_` digit grouping allowed (`1,024`);
//! - bool: `true` or `false`;
//! - `value_layout`: `Runs` or `Interleaved { max_back: 4 }` (spacing is
//!   ignored);
//! - codec: `None` or `Simdlz`;
//! - optional codec: `None` or `Some(Simdlz)` / `Some(None)`.
//!
//! **Range column.** The text must say the range the open-time validation
//! enforces, and the test drives that validation to prove it: for an
//! integer option written `lo..=hi` (anywhere in the cell, grouping
//! allowed, any other words around it are free), the store opens with `lo`
//! and with `hi`, and `Err(InvalidArgument)` naming the option comes back
//! for `lo - 1` (when `lo > 0`) and `hi + 1` (when `hi` is below the
//! field's type maximum). A bound outside the field's type is a documented
//! mismatch. Per option:
//!
//! - integers: `lo..=hi`; `old_version_inline_max` is `0..=inline_value_max`
//!   (the symbolic upper bound, written exactly so; the test probes it with
//!   the default `inline_value_max`);
//! - `lean_pages`: the word `bool`;
//! - `value_layout`: the word `Runs` and the `max_back` range `1..=16`;
//! - `compression.codec`: the words `None` and `Simdlz`;
//! - `compression.bottommost_codec`: the words `None` and `Some`.
//!
//! # 2. Every option appears
//!
//! In `COMPRESSION.md` (whole file) and in the README's Settings section,
//! each of these appears as written: `value_layout`, `max_back`,
//! `inline_value_max`, `old_version_inline_max`, `lean_pages`,
//! `interleave_get_pages`, `key_page_share`, `compression.codec`,
//! `compression.bottommost_codec`, `compression.min_value_bytes`,
//! `compression.threads`, `compression.decoder_contexts` (the dotted names
//! in full). The Settings section also links `COMPRESSION.md`, as
//! `[..](COMPRESSION.md)` (an anchor after it is fine).
//!
//! # 3. Source tags on every number of `COMPRESSION.md`
//!
//! Tag syntax: a bracket group `[tag]`, or `[tag, tag]`, where each tag is
//! one of exactly: `i13`, `i14`, `i15`, `i16`, `i17`, `I6d`, `slice 060`,
//! `slice 061`, `CE`, `OPT1`, `H1`, `DEF1`, `model`, `not measured` (case-sensitive; `CE`
//! and `OPT1` because their size proof and speed numbers are measured). A
//! bracket group that is a link, `[text](url)`, is not a tag. Any other
//! bracket group is an error ("unknown source tag"), so no tag can be
//! invented.
//!
//! What needs a tag: a **number** is a run of digits (with `.`, `,` or `_`
//! between digits: `638.96`, `1,024`) whose left neighbour is not a letter,
//! digit, `_`, `.`, `-`, `/`, `#` or `§`. So `1M`, `10M keys`, `3x`, `17`,
//! `1.0532x` are numbers; `i15`, `LZ4`, `x86`, `H1`, `R23`, `§I.7.3`,
//! `gh-all`, `v1.2` are not. Numbers inside backticks, inside headings,
//! inside the tags, in link URLs and inside fenced code blocks are not
//! checked, nor are the **Default and Range cells of the defaults table**
//! (every other cell of it, and every other table, is checked).
//!
//! Where the tag goes: in the same **unit** as the number. A unit is a
//! table row (the whole row), or a sentence of a paragraph or list item. A
//! sentence ends at `.`, `!` or `?` followed by whitespace or the end of
//! the block (not after `e.g.`, `i.e.`, `vs.`, `etc.`, `cf.`), so write the
//! tag before the full stop: `... at 1M keys [i15].` A sentence made only of
//! tags (`... keys. [i15]`) belongs to the sentence before it. A list item
//! or paragraph continues over its wrapped lines.
//!
//! # 4. Doc examples compile and run
//!
//! Rustdoc does not run doc tests on an integration-test crate, and
//! `lib.rs` is not this slice's file, so the examples are **duplicated in
//! this file verbatim** and run as ordinary tests; the test fails when the
//! two copies differ.
//!
//! - Every fenced block of `COMPRESSION.md` whose info string starts with
//!   `rust` must have the info string exactly `rust` (no `ignore`, no
//!   `no_run`, no `should_panic`) and its first line must be
//!   `// example: NAME`, `NAME` made of `a-z`, `0-9`, `_`.
//! - This file must hold, once per example, a region (put it at the end of
//!   the file, below the marker comment there):
//!
//!   ```text
//!   // BEGIN EXAMPLE NAME
//!   example! { NAME {
//!       ...the lines of the doc block after the first line...
//!   } }
//!   // END EXAMPLE NAME
//!   ```
//!
//!   `example!` turns the body into `#[test] fn NAME() { body }`, so the
//!   example is compiled and run. The body is the doc block's lines after
//!   the `// example:` line, compared after removing the common indent and
//!   trailing blanks. A hidden-line `# ` prefix is not supported: the
//!   block is shown as it runs. Doc examples use `gluon_storage::fs::SimFs`
//!   (no real disk).
//! - A region without a doc block, two regions of one name, and a doc
//!   block without a region are errors.
//! - `COMPRESSION.md` has at least one `rust` block (the settings example).
//!
//! # Ambiguities this file settles (the spec does not)
//!
//! - "Number" and "carries a source tag" are not defined in §I.6 or §I.8;
//!   sections 3's rules are this file's reading: strict enough to be
//!   mechanical, loose about words. Numbers in inline code (`` `1..=16` ``)
//!   are exempt so that option names and values can be quoted.
//! - Rows of the defaults table for options outside §I.6's list are not
//!   checked against `Options::default()`.
//! - `compression.decoder_contexts`' default is "set by P-dict" in §I.6;
//!   today `DEFAULT_DECODER_CONTEXTS` (8), and the table is compared with
//!   what the code says.

use std::path::{Path, PathBuf};

use gluon_storage::budget::{MIN_METADATA_BYTES, background_reserve, decoder_pool_bytes};
use gluon_storage::db::{Background, ValueLayout};
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Error, Options};

// ───────────────────────────── the options of §I.6 ─────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Int,
    Bool,
    Layout,
    Codec,
    OptCodec,
}

/// The §I.6 options of the defaults tables, with their kind.
const OPTIONS: [(&str, Kind); 11] = [
    ("value_layout", Kind::Layout),
    ("interleave_get_pages", Kind::Int),
    ("inline_value_max", Kind::Int),
    ("old_version_inline_max", Kind::Int),
    ("lean_pages", Kind::Bool),
    ("key_page_share", Kind::Int),
    ("compression.codec", Kind::Codec),
    ("compression.bottommost_codec", Kind::OptCodec),
    ("compression.min_value_bytes", Kind::Int),
    ("compression.threads", Kind::Int),
    ("compression.decoder_contexts", Kind::Int),
];

/// Every name each document must mention (section 2).
const MENTIONS: [&str; 12] = [
    "value_layout",
    "max_back",
    "inline_value_max",
    "old_version_inline_max",
    "lean_pages",
    "interleave_get_pages",
    "key_page_share",
    "compression.codec",
    "compression.bottommost_codec",
    "compression.min_value_bytes",
    "compression.threads",
    "compression.decoder_contexts",
];

/// The source tags of section 3.
const TAGS: [&str; 14] = [
    "i13",
    "i14",
    "i15",
    "i16",
    "i17",
    "I6d",
    "slice 060",
    "slice 061",
    "CE",
    "OPT1",
    "H1",
    "DEF1",
    "model",
    "not measured",
];

fn kind_of(name: &str) -> Kind {
    OPTIONS
        .iter()
        .find(|(n, _)| *n == name)
        .unwrap_or_else(|| panic!("{name} is not a §I.6 option"))
        .1
}

/// What `Options::default()` says for `name`, normalised: integers and
/// bools as `to_string`, enums as `Debug` with the spaces removed.
fn expected_default(name: &str) -> String {
    let o = Options::default();
    let c = &o.compression;
    match name {
        "value_layout" => squash(&format!("{:?}", o.value_layout)),
        "interleave_get_pages" => o.interleave_get_pages.to_string(),
        "inline_value_max" => o.inline_value_max.to_string(),
        "old_version_inline_max" => o.old_version_inline_max.to_string(),
        "lean_pages" => o.lean_pages.to_string(),
        "key_page_share" => o.key_page_share.to_string(),
        "compression.codec" => format!("{:?}", c.codec),
        "compression.bottommost_codec" => format!("{:?}", c.bottommost_codec),
        "compression.min_value_bytes" => c.min_value_bytes.to_string(),
        "compression.threads" => c.threads.to_string(),
        "compression.decoder_contexts" => c.decoder_contexts.to_string(),
        _ => panic!("{name} is not a §I.6 option"),
    }
}

fn squash(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

// ───────────────────────────── reading the documents ─────────────────────────────

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn read_doc(name: &str) -> Result<String, String> {
    let p = repo_root().join(name);
    std::fs::read_to_string(&p).map_err(|e| {
        format!(
            "{name} is missing or unreadable ({}): {e}. Slice DOC1 writes it.",
            p.display()
        )
    })
}

fn compression_md() -> Result<String, String> {
    read_doc("COMPRESSION.md")
}

/// The README's Settings section: from its heading to the next heading of
/// the same or a higher level.
fn readme_settings() -> Result<String, String> {
    section(&read_doc("README.md")?, "Settings")
}

fn heading(line: &str) -> Option<(usize, &str)> {
    let t = line.trim_start();
    let level = t.chars().take_while(|c| *c == '#').count();
    if (1..=6).contains(&level) && t[level..].starts_with(' ') {
        Some((level, t[level..].trim()))
    } else {
        None
    }
}

fn section(md: &str, title: &str) -> Result<String, String> {
    let mut out = Vec::new();
    let mut level = None;
    let mut fenced = false;
    for line in md.lines() {
        if line.trim_start().starts_with("```") {
            fenced = !fenced;
        }
        if let (false, Some((l, t))) = (fenced, heading(line)) {
            match level {
                None if t == title => {
                    level = Some(l);
                    continue;
                }
                Some(start) if l <= start => break,
                _ => {}
            }
        }
        if level.is_some() {
            out.push(line);
        }
    }
    if level.is_none() {
        return Err(format!("no `{title}` heading found"));
    }
    Ok(out.join("\n"))
}

// ───────────────────────────── tables ─────────────────────────────

struct Table {
    /// 1-based line of the header, within the text parsed.
    line: usize,
    header: Vec<String>,
    /// (1-based line, cells) of every row after the separator.
    rows: Vec<(usize, Vec<String>)>,
}

fn split_row(line: &str) -> Vec<String> {
    let t = line.trim();
    let t = t.strip_prefix('|').unwrap_or(t);
    let t = t.strip_suffix('|').unwrap_or(t);
    t.split('|').map(|c| c.trim().to_string()).collect()
}

fn is_separator(cells: &[String]) -> bool {
    !cells.is_empty()
        && cells
            .iter()
            .all(|c| !c.is_empty() && c.chars().all(|ch| ch == '-' || ch == ':'))
}

fn parse_tables(md: &str) -> Vec<Table> {
    let lines: Vec<&str> = md.lines().collect();
    let mut tables = Vec::new();
    let mut fenced = false;
    let mut i = 0;
    while i < lines.len() {
        let l = lines[i];
        if l.trim_start().starts_with("```") {
            fenced = !fenced;
        }
        if !fenced
            && l.trim_start().starts_with('|')
            && i + 1 < lines.len()
            && is_separator(&split_row(lines[i + 1]))
            && lines[i + 1].trim_start().starts_with('|')
        {
            let header = split_row(l);
            let mut rows = Vec::new();
            let mut j = i + 2;
            while j < lines.len() && lines[j].trim_start().starts_with('|') {
                rows.push((j + 1, split_row(lines[j])));
                j += 1;
            }
            tables.push(Table {
                line: i + 1,
                header,
                rows,
            });
            i = j;
            continue;
        }
        i += 1;
    }
    tables
}

fn plain(cell: &str) -> String {
    cell.replace(['`', '*'], "").trim().to_string()
}

/// The column of `name` (case-insensitive) in a header.
fn column(header: &[String], name: &str) -> Option<usize> {
    header
        .iter()
        .position(|h| plain(h).eq_ignore_ascii_case(name))
}

/// The columns (option, default, range) of a defaults table's header.
fn defaults_columns(t: &Table) -> Option<(usize, usize, usize)> {
    Some((
        column(&t.header, "option")?,
        column(&t.header, "default")?,
        column(&t.header, "range")?,
    ))
}

fn defaults_table(md: &str) -> Result<Table, String> {
    let mut found: Vec<Table> = parse_tables(md)
        .into_iter()
        .filter(|t| defaults_columns(t).is_some())
        .collect();
    match found.len() {
        1 => Ok(found.remove(0)),
        0 => Err(
            "no defaults table: a markdown table whose header has the columns \
                  Option, Default and Range"
                .to_string(),
        ),
        n => Err(format!(
            "{n} defaults tables (lines {}): exactly one is allowed",
            found
                .iter()
                .map(|t| t.line.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}

/// A cell's value: its first backtick span, else the whole cell.
fn cell_value(cell: &str) -> String {
    if let Some(a) = cell.find('`')
        && let Some(b) = cell[a + 1..].find('`')
    {
        return cell[a + 1..a + 1 + b].trim().to_string();
    }
    cell.trim().to_string()
}

/// Parses a number at the start of `s`, allowing `,` and `_` digit
/// grouping (a `,` only before exactly three digits). Returns it and the
/// rest of `s`.
fn parse_num(s: &str) -> Option<(i128, &str)> {
    let b = s.as_bytes();
    let mut i = 0;
    let mut v: i128 = 0;
    if i >= b.len() || !b[i].is_ascii_digit() {
        return None;
    }
    while i < b.len() {
        if b[i].is_ascii_digit() {
            v = v.checked_mul(10)?.checked_add(i128::from(b[i] - b'0'))?;
            i += 1;
        } else if (b[i] == b'_' && i + 1 < b.len() && b[i + 1].is_ascii_digit())
            || (b[i] == b','
                && i + 3 < b.len()
                && b[i + 1..i + 4].iter().all(u8::is_ascii_digit)
                && !(i + 4 < b.len() && b[i + 4].is_ascii_digit()))
        {
            i += 1;
        } else {
            break;
        }
    }
    Some((v, &s[i..]))
}

#[derive(Debug, PartialEq, Eq)]
enum Hi {
    Num(i128),
    Sym(String),
}

/// The first `lo..=hi` of `text` (backticks ignored): `hi` is a number or
/// an identifier.
fn find_range(text: &str) -> Option<(i128, Hi)> {
    let t = text.replace('`', "");
    let mut from = 0;
    while let Some(p) = t[from..].find("..=") {
        let at = from + p;
        // The number ending right before `..=`.
        let before = &t[..at];
        let start = before
            .rfind(|c: char| !(c.is_ascii_digit() || c == ',' || c == '_'))
            .map_or(0, |i| i + 1);
        let after = &t[at + 3..];
        if let Some((lo, rest)) = parse_num(&before[start..])
            && rest.is_empty()
        {
            if let Some((hi, _)) = parse_num(after) {
                return Some((lo, Hi::Num(hi)));
            }
            let ident: String = after
                .chars()
                .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                .collect();
            if !ident.is_empty() {
                return Some((lo, Hi::Sym(ident)));
            }
        }
        from = at + 3;
    }
    None
}

fn words(text: &str) -> Vec<String> {
    text.replace('`', "")
        .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
}

/// What the Default and Range cells of one row say, parsed; `Err` is a
/// problem to report.
struct Row {
    default: Result<String, String>,
    range: Result<Range, String>,
}

#[derive(Debug, PartialEq, Eq)]
enum Range {
    Ints(i128, Hi),
    Bool,
    Layout(i128, Hi),
    Codec,
    OptCodec,
}

fn parse_row(name: &str, default_cell: &str, range_cell: &str) -> Row {
    let kind = kind_of(name);
    let v = cell_value(default_cell);
    let default = if kind == Kind::Int {
        match parse_num(&v) {
            Some((n, rest)) if rest.trim().is_empty() => Ok(n.to_string()),
            _ => Err(format!(
                "default `{default_cell}` is not an integer (grouping with , or _ is fine)"
            )),
        }
    } else {
        Ok(squash(&v))
    };
    let w = words(range_cell);
    let has = |x: &str| w.iter().any(|y| y == x);
    let range = match kind {
        Kind::Int => match find_range(range_cell) {
            Some((lo, hi)) => Ok(Range::Ints(lo, hi)),
            None => Err(format!("range `{range_cell}` has no `lo..=hi`")),
        },
        Kind::Bool => {
            if has("bool") || (has("true") && has("false")) {
                Ok(Range::Bool)
            } else {
                Err(format!("range `{range_cell}` must say `bool`"))
            }
        }
        Kind::Layout => match find_range(range_cell) {
            Some((lo, hi)) if has("Runs") => Ok(Range::Layout(lo, hi)),
            _ => Err(format!(
                "range `{range_cell}` must say `Runs` and the max_back range `1..=16`"
            )),
        },
        Kind::Codec => {
            if has("None") && has("Simdlz") {
                Ok(Range::Codec)
            } else {
                Err(format!(
                    "range `{range_cell}` must name `None` and `Simdlz`"
                ))
            }
        }
        Kind::OptCodec => {
            if has("None") && has("Some") {
                Ok(Range::OptCodec)
            } else {
                Err(format!("range `{range_cell}` must name `None` and `Some`"))
            }
        }
    };
    Row { default, range }
}

/// The §I.6 rows of a defaults table: (name, line, parsed row).
type Rows = Vec<(&'static str, usize, Row)>;

/// The rows of the defaults table of `md` for the §I.6 options. Problems
/// (missing, duplicate rows) are returned beside them.
fn read_defaults(md: &str) -> Result<(Rows, Vec<String>), String> {
    let t = defaults_table(md)?;
    let (co, cd, cr) = defaults_columns(&t).unwrap();
    let mut problems = Vec::new();
    let mut rows = Vec::new();
    for (name, _) in OPTIONS {
        let mine: Vec<&(usize, Vec<String>)> = t
            .rows
            .iter()
            .filter(|(_, cells)| cells.get(co).map(|c| plain(c)) == Some(name.to_string()))
            .collect();
        match mine.as_slice() {
            [] => problems.push(format!("the defaults table has no row for `{name}`")),
            [(line, cells)] => {
                let get = |i: usize| cells.get(i).cloned().unwrap_or_default();
                rows.push((name, *line, parse_row(name, &get(cd), &get(cr))));
            }
            many => problems.push(format!(
                "`{name}` has {} rows (lines {}): one is allowed",
                many.len(),
                many.iter()
                    .map(|(l, _)| l.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            )),
        }
    }
    Ok((rows, problems))
}

/// Section 1, defaults column.
fn check_defaults(md: &str) -> Vec<String> {
    let (rows, mut problems) = match read_defaults(md) {
        Ok(x) => x,
        Err(e) => return vec![e],
    };
    for (name, line, row) in rows {
        match row.default {
            Err(e) => problems.push(format!("line {line}, `{name}`: {e}")),
            Ok(got) => {
                let want = expected_default(name);
                if got != want {
                    problems.push(format!(
                        "line {line}, `{name}`: the table says default `{got}`, \
                         Options::default() says `{want}`"
                    ));
                }
            }
        }
    }
    problems
}

// ───────────────────────────── validation probes ─────────────────────────────

/// A small store's options, as `options_ilv`'s: the budget raised so the
/// shares fit whatever the probe sets.
fn base() -> Options {
    let mut o = Options::default();
    o.memtable_bytes = 8 << 20;
    o.wal_segment_bytes = 4 << 20;
    o.table_bytes = 4 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 128;
    o.block_cache_bytes = 4 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o
}

fn open(o: &Options) -> gluon_storage::Result<Db> {
    let mut o = o.clone();
    let need = (o.memtable_bytes as u64) * (o.max_imms as u64 + 1)
        + o.block_cache_bytes
        + background_reserve(&o)
        + decoder_pool_bytes(&o)
        + MIN_METADATA_BYTES;
    o.memory_budget = o.memory_budget.max(need);
    let fs = SimFs::new();
    Db::open(std::sync::Arc::new(fs), Path::new("/db"), o)
}

/// Sets integer option `name` to `v` on `o`; `None` when `v` does not fit
/// the field's type.
fn set_int(o: &mut Options, name: &str, v: i128) -> Option<()> {
    fn u8_of(v: i128) -> Option<u8> {
        u8::try_from(v).ok()
    }
    fn u32_of(v: i128) -> Option<u32> {
        u32::try_from(v).ok()
    }
    match name {
        "interleave_get_pages" => o.interleave_get_pages = u8_of(v)?,
        "inline_value_max" => o.inline_value_max = u32_of(v)?,
        "old_version_inline_max" => o.old_version_inline_max = u32_of(v)?,
        "key_page_share" => o.key_page_share = u8_of(v)?,
        "compression.min_value_bytes" => o.compression.min_value_bytes = u32_of(v)?,
        "compression.threads" => o.compression.threads = u8_of(v)?,
        "compression.decoder_contexts" => o.compression.decoder_contexts = u8_of(v)?,
        // `value_layout`'s integer is `max_back`.
        "value_layout" => {
            o.value_layout = ValueLayout::Interleaved {
                max_back: u8_of(v)?,
            }
        }
        _ => panic!("{name} is not an integer option"),
    }
    Some(())
}

/// Opens a store with `name` = `v`: `Ok(true)` opened, `Ok(false)` was
/// refused as `InvalidArgument` naming `name`, `Err` anything else.
fn opens_with(name: &str, v: i128, prep: impl Fn(&mut Options)) -> Result<Option<bool>, String> {
    let mut o = base();
    prep(&mut o);
    if set_int(&mut o, name, v).is_none() {
        return Ok(None);
    }
    match open(&o) {
        Ok(db) => {
            db.close().map_err(|e| format!("close: {e}"))?;
            Ok(Some(true))
        }
        Err(Error::InvalidArgument(m)) if m.contains(name) => Ok(Some(false)),
        Err(Error::InvalidArgument(m)) => Err(format!(
            "{name} = {v} was refused, but the message does not name the option: {m:?}"
        )),
        Err(e) => Err(format!("{name} = {v}: open failed with {e}")),
    }
}

/// Section 1, range column of an integer option: the store opens with
/// both bounds and refuses the values just outside them.
fn probe_ints(name: &str, lo: i128, hi: i128, prep: impl Fn(&mut Options) + Copy) -> Vec<String> {
    let mut problems = Vec::new();
    let mut want = |v: i128, ok: bool, what: &str| match opens_with(name, v, prep) {
        Ok(Some(got)) if got == ok => {}
        Ok(Some(got)) => problems.push(format!(
            "`{name}` {what} {v}: the document's range implies it {}, the store {}",
            if ok { "opens" } else { "is refused" },
            if got { "opened" } else { "refused it" }
        )),
        Ok(None) => {
            if ok {
                problems.push(format!(
                    "`{name}`: the documented bound {v} does not fit the field's type"
                ))
            }
        }
        Err(e) => problems.push(e),
    };
    want(lo, true, "lower bound");
    want(hi, true, "upper bound");
    if lo > 0 {
        want(lo - 1, false, "one below the lower bound");
    }
    want(hi + 1, false, "one above the upper bound");
    problems
}

/// Section 1, range column.
fn check_ranges(md: &str) -> Vec<String> {
    let (rows, mut problems) = match read_defaults(md) {
        Ok(x) => x,
        Err(e) => return vec![e],
    };
    for (name, line, row) in rows {
        let range = match row.range {
            Ok(r) => r,
            Err(e) => {
                problems.push(format!("line {line}, `{name}`: {e}"));
                continue;
            }
        };
        let mut found = |ps: Vec<String>| {
            problems.extend(ps.into_iter().map(|p| format!("line {line}: {p}")));
        };
        match (name, range) {
            ("old_version_inline_max", Range::Ints(lo, hi)) => {
                if lo != 0 || hi != Hi::Sym("inline_value_max".into()) {
                    problems.push(format!(
                        "line {line}, `{name}`: the range must be `0..=inline_value_max`, got \
                         {lo}..={hi:?}"
                    ));
                } else {
                    // 0 and inline_value_max open; inline_value_max + 1 does not.
                    let inline = i128::from(Options::default().inline_value_max);
                    let mut ps = Vec::new();
                    for (v, ok) in [(0, true), (inline, true), (inline + 1, false)] {
                        match opens_with(name, v, |_| {}) {
                            Ok(Some(got)) if got == ok => {}
                            Ok(got) => ps.push(format!(
                                "`{name}` = {v} (inline_value_max {inline}): want opens={ok}, \
                                 got {got:?}"
                            )),
                            Err(e) => ps.push(e),
                        }
                    }
                    found(ps);
                }
            }
            (_, Range::Ints(lo, Hi::Num(hi))) => found(probe_ints(name, lo, hi, |_| {})),
            (_, Range::Ints(_, Hi::Sym(s))) => problems.push(format!(
                "line {line}, `{name}`: a symbolic upper bound `{s}` is only allowed for \
                 old_version_inline_max"
            )),
            (_, Range::Layout(lo, Hi::Num(hi))) => found(probe_ints(name, lo, hi, |_| {})),
            (_, Range::Layout(..)) => {
                problems.push(format!("line {line}, `{name}`: max_back needs `lo..=hi`"))
            }
            // Bool, codec ranges have nothing to probe: every value is valid.
            (_, Range::Bool | Range::Codec | Range::OptCodec) => {}
        }
    }
    problems
}

// ───────────────────────────── mentions ─────────────────────────────

fn check_mentions(text: &str) -> Vec<String> {
    MENTIONS
        .iter()
        .filter(|m| !text.contains(*m))
        .map(|m| format!("`{m}` does not appear"))
        .collect()
}

// ───────────────────────────── source tags ─────────────────────────────

/// A paragraph, list item or table row, with the line it starts on.
struct Unit {
    line: usize,
    text: String,
    row: bool,
}

/// Replaces every backtick span with `◇` (no digit, no full stop).
fn strip_code(s: &str) -> String {
    let mut out = String::new();
    let mut inside = false;
    for c in s.chars() {
        if c == '`' {
            if inside {
                out.push('◇');
            }
            inside = !inside;
        } else if !inside {
            out.push(c);
        }
    }
    out
}

fn list_marker_len(t: &str) -> usize {
    for m in ["- ", "* ", "+ "] {
        if t.starts_with(m) {
            return m.len();
        }
    }
    let d = t.chars().take_while(char::is_ascii_digit).count();
    if d > 0 && (t[d..].starts_with(". ") || t[d..].starts_with(") ")) {
        return d + 2;
    }
    0
}

fn units(md: &str) -> Vec<Unit> {
    // Default and Range columns of the defaults table, by row line.
    let mut blank: std::collections::HashMap<usize, (usize, usize)> = Default::default();
    for t in parse_tables(md) {
        if let Some((_, cd, cr)) = defaults_columns(&t) {
            blank.insert(t.line, (cd, cr));
            for (l, _) in &t.rows {
                blank.insert(*l, (cd, cr));
            }
        }
    }
    let mut out = Vec::new();
    let mut cur: Option<Unit> = None;
    let mut fenced = false;
    let flush = |cur: &mut Option<Unit>, out: &mut Vec<Unit>| {
        if let Some(u) = cur.take() {
            out.push(u);
        }
    };
    for (i, raw) in md.lines().enumerate() {
        let line = i + 1;
        let t = raw.trim_start();
        if t.starts_with("```") {
            flush(&mut cur, &mut out);
            fenced = !fenced;
            continue;
        }
        if fenced {
            continue;
        }
        let t = t.trim_start_matches('>').trim_start();
        if t.is_empty() || heading(t).is_some() || t.starts_with("<!--") {
            flush(&mut cur, &mut out);
            continue;
        }
        if t.starts_with('|') {
            flush(&mut cur, &mut out);
            let mut cells = split_row(t);
            if is_separator(&cells) {
                continue;
            }
            if let Some((cd, cr)) = blank.get(&line) {
                for c in [*cd, *cr] {
                    if let Some(x) = cells.get_mut(c) {
                        x.clear();
                    }
                }
            }
            out.push(Unit {
                line,
                text: strip_code(&cells.join(" ")),
                row: true,
            });
            continue;
        }
        let m = list_marker_len(t);
        if m > 0 {
            flush(&mut cur, &mut out);
            cur = Some(Unit {
                line,
                text: strip_code(&t[m..]),
                row: false,
            });
            continue;
        }
        match &mut cur {
            Some(u) => {
                u.text.push(' ');
                u.text.push_str(&strip_code(t));
            }
            None => {
                cur = Some(Unit {
                    line,
                    text: strip_code(t),
                    row: false,
                })
            }
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// Splits at `.`, `!`, `?` followed by whitespace or the end, except after
/// `e.g.`, `i.e.`, `vs.`, `etc.`, `cf.`.
fn sentences(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut cur = String::new();
    for (i, &c) in chars.iter().enumerate() {
        cur.push(c);
        if matches!(c, '.' | '!' | '?') && chars.get(i + 1).is_none_or(|n| n.is_whitespace()) {
            let low = cur.to_ascii_lowercase();
            if ["e.g.", "i.e.", "vs.", "etc.", "cf."]
                .iter()
                .any(|a| low.ends_with(a))
            {
                continue;
            }
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

struct Analysis {
    numbers: Vec<String>,
    tags: Vec<String>,
    errors: Vec<String>,
    /// Text left once tags are removed, punctuation and spaces ignored.
    has_text: bool,
}

fn analyze(s: &str) -> Analysis {
    let ch: Vec<char> = s.chars().collect();
    let mut clean = String::new();
    let mut tags = Vec::new();
    let mut errors = Vec::new();
    let mut i = 0;
    while i < ch.len() {
        if ch[i] == '['
            && let Some(close) = ch[i..].iter().position(|c| *c == ']')
        {
            let inner: String = ch[i + 1..i + close].iter().collect();
            let after = i + close + 1;
            if ch.get(after) == Some(&'(')
                && let Some(end) = ch[after..].iter().position(|c| *c == ')')
            {
                // A link: keep its text, drop its URL.
                clean.push_str(&inner);
                i = after + end + 1;
                continue;
            }
            for t in inner.split(',').map(str::trim) {
                if TAGS.contains(&t) {
                    tags.push(t.to_string());
                } else {
                    errors.push(format!("unknown source tag [{inner}]"));
                    break;
                }
            }
            i = after;
            continue;
        }
        clean.push(ch[i]);
        i += 1;
    }
    Analysis {
        numbers: numbers(&clean),
        tags,
        errors,
        has_text: clean.chars().any(|c| c.is_alphanumeric()),
    }
}

/// The numbers of section 3.
fn numbers(s: &str) -> Vec<String> {
    let ch: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < ch.len() {
        if !ch[i].is_ascii_digit() {
            i += 1;
            continue;
        }
        let ok = i == 0 || {
            let p = ch[i - 1];
            !(p.is_alphanumeric() || "_.-/#§".contains(p))
        };
        let mut j = i;
        while j < ch.len()
            && (ch[j].is_ascii_digit()
                || (matches!(ch[j], '.' | ',' | '_')
                    && ch.get(j + 1).is_some_and(char::is_ascii_digit)))
        {
            j += 1;
        }
        if ok {
            out.push(ch[i..j].iter().collect());
        }
        i = j;
    }
    out
}

/// Section 3: every number carries a tag; every tag is on the list.
fn check_tags(md: &str) -> Vec<String> {
    let mut problems = Vec::new();
    for u in units(md) {
        let parts = if u.row {
            vec![u.text.clone()]
        } else {
            sentences(&u.text)
        };
        let mut an: Vec<(String, Analysis)> = Vec::new();
        for s in parts {
            let a = analyze(&s);
            match an.last_mut() {
                Some((_, prev)) if !a.has_text && !a.tags.is_empty() => {
                    // A sentence made only of tags belongs to the one before.
                    prev.tags.extend(a.tags);
                    prev.errors.extend(a.errors);
                }
                _ => an.push((s, a)),
            }
        }
        for (s, a) in an {
            for e in &a.errors {
                problems.push(format!("line {}: {e} in: {}", u.line, s.trim()));
            }
            if !a.numbers.is_empty() && a.tags.is_empty() {
                problems.push(format!(
                    "line {}: number {} has no source tag in: {}",
                    u.line,
                    a.numbers.join(", "),
                    s.trim()
                ));
            }
        }
    }
    problems
}

// ───────────────────────────── examples ─────────────────────────────

struct Block {
    line: usize,
    info: String,
    body: Vec<String>,
}

fn fenced_blocks(md: &str) -> Vec<Block> {
    let mut out = Vec::new();
    let mut cur: Option<Block> = None;
    for (i, l) in md.lines().enumerate() {
        let t = l.trim_start();
        if let Some(rest) = t.strip_prefix("```") {
            match cur.take() {
                Some(b) => out.push(b),
                None => {
                    cur = Some(Block {
                        line: i + 1,
                        info: rest.trim().to_string(),
                        body: Vec::new(),
                    })
                }
            }
        } else if let Some(b) = &mut cur {
            b.body.push(l.to_string());
        }
    }
    out
}

/// Removes the common indent and trailing blank lines and spaces.
fn dedent(lines: &[String]) -> Vec<String> {
    let lines: Vec<&str> = lines.iter().map(|l| l.trim_end()).collect();
    let indent = lines
        .iter()
        .filter(|l| !l.is_empty())
        .map(|l| l.len() - l.trim_start().len())
        .min()
        .unwrap_or(0);
    let mut v: Vec<String> = lines
        .iter()
        .map(|l| l.get(indent..).unwrap_or("").to_string())
        .collect();
    while v.last().is_some_and(|l| l.is_empty()) {
        v.pop();
    }
    while v.first().is_some_and(|l| l.is_empty()) {
        v.remove(0);
    }
    v
}

const BEGIN: &str = "// BEGIN EXAMPLE ";
const END: &str = "// END EXAMPLE ";

/// The regions of `src`: name to body (dedented).
fn regions(src: &str) -> Result<Vec<(String, Vec<String>)>, Vec<String>> {
    let mut out: Vec<(String, Vec<String>)> = Vec::new();
    let mut errs = Vec::new();
    let mut cur: Option<(String, Vec<String>)> = None;
    for (i, l) in src.lines().enumerate() {
        let t = l.trim();
        if let Some(n) = t.strip_prefix(BEGIN) {
            if cur.is_some() {
                errs.push(format!("line {}: BEGIN inside a region", i + 1));
            }
            cur = Some((n.trim().to_string(), Vec::new()));
        } else if let Some(n) = t.strip_prefix(END) {
            match cur.take() {
                Some((name, body)) if name == n.trim() => {
                    let mut body = dedent(&body);
                    let first = format!("example! {{ {name} {{");
                    if body.first() == Some(&first)
                        && body.last().map(String::as_str) == Some("} }")
                    {
                        body.remove(0);
                        body.pop();
                        out.push((name, dedent(&body)));
                    } else {
                        errs.push(format!(
                            "region {name}: the first line must be `{first}` and the last `}} }}`"
                        ));
                    }
                }
                _ => errs.push(format!(
                    "line {}: END {} without its BEGIN",
                    i + 1,
                    n.trim()
                )),
            }
        } else if let Some((_, body)) = &mut cur {
            body.push(l.to_string());
        }
    }
    if let Some((n, _)) = cur {
        errs.push(format!("region {n} has no END"));
    }
    if errs.is_empty() { Ok(out) } else { Err(errs) }
}

fn valid_name(n: &str) -> bool {
    !n.is_empty()
        && n.chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

/// Section 4: `md`'s rust blocks equal the regions of `src`.
fn check_examples(md: &str, src: &str) -> Vec<String> {
    let mut problems = Vec::new();
    let regs = match regions(src) {
        Ok(r) => r,
        Err(e) => return e,
    };
    let mut used = Vec::new();
    let mut n_rust = 0;
    for b in fenced_blocks(md) {
        if !b.info.starts_with("rust") {
            continue;
        }
        n_rust += 1;
        if b.info != "rust" {
            problems.push(format!(
                "line {}: info string `{}` must be exactly `rust`",
                b.line, b.info
            ));
            continue;
        }
        let body = dedent(&b.body);
        let name = body
            .first()
            .and_then(|l| l.strip_prefix("// example: "))
            .map(|n| n.trim().to_string());
        let Some(name) = name.filter(|n| valid_name(n)) else {
            problems.push(format!(
                "line {}: a rust block must start with `// example: NAME` (a-z, 0-9, _)",
                b.line
            ));
            continue;
        };
        let want = dedent(&body[1..]);
        let found: Vec<&(String, Vec<String>)> = regs.iter().filter(|(n, _)| *n == name).collect();
        match found.as_slice() {
            [] => problems.push(format!(
                "line {}: example `{name}` has no `BEGIN EXAMPLE {name}` region in docs_sync.rs",
                b.line
            )),
            [(_, got)] => {
                if *got != want {
                    let at = got
                        .iter()
                        .zip(&want)
                        .position(|(a, b)| a != b)
                        .unwrap_or(got.len().min(want.len()));
                    problems.push(format!(
                        "line {}: example `{name}` differs from its copy in docs_sync.rs at \
                         body line {} (doc: {:?}, copy: {:?})",
                        b.line,
                        at + 1,
                        want.get(at),
                        got.get(at)
                    ));
                }
            }
            _ => problems.push(format!("example `{name}` has two regions in docs_sync.rs")),
        }
        used.push(name);
    }
    if n_rust == 0 {
        problems.push("no `rust` example block: the settings example is required".to_string());
    }
    for (name, _) in &regs {
        if !used.contains(name) {
            problems.push(format!(
                "region `{name}` in docs_sync.rs has no block in COMPRESSION.md"
            ));
        }
    }
    problems
}

// ───────────────────────────── the tests on the real documents ─────────────────────────────

#[track_caller]
fn assert_clean(what: &str, problems: Vec<String>) {
    assert!(
        problems.is_empty(),
        "{what}: {} problem(s):\n  - {}",
        problems.len(),
        problems.join("\n  - ")
    );
}

#[track_caller]
fn doc(r: Result<String, String>) -> String {
    r.unwrap_or_else(|e| panic!("{e}"))
}

#[test]
fn compression_md_defaults_table_equals_options_default() {
    assert_clean(
        "COMPRESSION.md defaults table",
        check_defaults(&doc(compression_md())),
    );
}

#[test]
fn readme_settings_defaults_table_equals_options_default() {
    assert_clean(
        "README.md Settings defaults table",
        check_defaults(&doc(readme_settings())),
    );
}

#[test]
fn compression_md_ranges_equal_the_validated_ranges() {
    assert_clean(
        "COMPRESSION.md ranges",
        check_ranges(&doc(compression_md())),
    );
}

#[test]
fn readme_settings_ranges_equal_the_validated_ranges() {
    assert_clean(
        "README.md Settings ranges",
        check_ranges(&doc(readme_settings())),
    );
}

#[test]
fn compression_md_mentions_every_option() {
    assert_clean(
        "COMPRESSION.md mentions",
        check_mentions(&doc(compression_md())),
    );
}

#[test]
fn readme_settings_mentions_every_option_and_links_the_guide() {
    let s = doc(readme_settings());
    let mut p = check_mentions(&s);
    if !s.contains("](COMPRESSION.md") {
        p.push("the Settings section does not link `[..](COMPRESSION.md)`".to_string());
    }
    assert_clean("README.md Settings mentions", p);
}

#[test]
fn compression_md_numbers_carry_source_tags() {
    assert_clean("COMPRESSION.md tags", check_tags(&doc(compression_md())));
}

#[test]
fn compression_md_examples_are_the_ones_this_file_runs() {
    assert_clean(
        "COMPRESSION.md examples",
        check_examples(&doc(compression_md()), include_str!("docs_sync.rs")),
    );
}

// ───────────────────────────── self-tests of the checkers (green now) ─────────────────────────────

fn md(lines: &[&str]) -> String {
    lines.join("\n")
}

/// A defaults table that matches today's `Options::default()`, built from
/// the code so the test does not freeze today's numbers.
fn good_table() -> String {
    let mut v = vec![
        "| Option | Default | Range | Evidence |".to_string(),
        "|---|---|---|---|".to_string(),
    ];
    for (name, kind) in OPTIONS {
        let (def, range) = match (name, kind) {
            ("value_layout", _) => (
                format!("`{:?}`", Options::default().value_layout),
                "`Runs`, or `max_back` 1..=16".to_string(),
            ),
            ("interleave_get_pages", _) => (expected_default(name), "1..=64".into()),
            ("inline_value_max", _) => (expected_default(name), "0..=2,048".into()),
            ("old_version_inline_max", _) => {
                (expected_default(name), "0..=inline_value_max".into())
            }
            ("key_page_share", _) => (expected_default(name), "0..=100".into()),
            ("compression.min_value_bytes", _) => (expected_default(name), "64..=65,536".into()),
            ("compression.threads", _) => (expected_default(name), "1..=16".into()),
            ("compression.decoder_contexts", _) => (expected_default(name), "1..=64".into()),
            (_, Kind::Bool) => (expected_default(name), "bool".into()),
            (_, Kind::Codec) => (
                format!("`{}`", expected_default(name)),
                "`None`, `Simdlz`".into(),
            ),
            (_, Kind::OptCodec) => (
                format!("`{}` (= same as `codec`)", expected_default(name)),
                "`None`, `Some(codec)`".into(),
            ),
            _ => unreachable!(),
        };
        v.push(format!("| `{name}` | {def} | {range} | slice 99 |"));
    }
    v.join("\n")
}

#[test]
fn selftest_a_matching_defaults_table_passes_defaults_and_ranges() {
    let t = good_table();
    assert_clean("good table, defaults", check_defaults(&t));
    assert_clean("good table, ranges", check_ranges(&t));
}

#[test]
fn selftest_defaults_table_errors_are_found() {
    let good = good_table();
    // A wrong default, a missing row, a duplicate row, no table, two tables.
    let wrong = good.replace(
        &format!(
            "| `key_page_share` | {} |",
            expected_default("key_page_share")
        ),
        "| `key_page_share` | 51 |",
    );
    assert_ne!(wrong, good);
    let p = check_defaults(&wrong);
    assert!(p.iter().any(|m| m.contains("key_page_share")), "{p:?}");
    let missing: String = good
        .lines()
        .filter(|l| !l.contains("`lean_pages`"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        check_defaults(&missing)
            .iter()
            .any(|m| m.contains("no row for `lean_pages`"))
    );
    let dup = format!("{good}\n| `lean_pages` | true | bool | x |");
    assert!(check_defaults(&dup).iter().any(|m| m.contains("2 rows")));
    assert!(check_defaults("no table here")[0].contains("no defaults table"));
    let two = format!("{good}\n\ntext\n\n{good}");
    assert!(check_defaults(&two)[0].contains("2 defaults tables"));
    // Not an integer.
    let nan = good.replace(
        &format!(
            "| `compression.threads` | {} |",
            expected_default("compression.threads")
        ),
        "| `compression.threads` | two |",
    );
    assert!(
        check_defaults(&nan)
            .iter()
            .any(|m| m.contains("not an integer"))
    );
}

/// `table` with the Range cell of `name`'s row replaced.
fn with_range(table: &str, name: &str, range: &str) -> String {
    let key = format!("| `{name}` |");
    let mut hit = false;
    let out: Vec<String> = table
        .lines()
        .map(|l| {
            if l.starts_with(&key) {
                hit = true;
                let mut c = split_row(l);
                c[2] = range.to_string();
                format!("| {} |", c.join(" | "))
            } else {
                l.to_string()
            }
        })
        .collect();
    assert!(hit, "{name} has no row");
    out.join("\n")
}

#[test]
fn selftest_wrong_ranges_are_found_by_the_open_time_validation() {
    let good = good_table();
    // Each wrong range: one of the documented bounds is not the validated one.
    for (field, wrong) in [
        ("interleave_get_pages", "1..=65"),
        ("interleave_get_pages", "0..=64"),
        ("key_page_share", "0..=99"),
        ("inline_value_max", "0..=2,049"),
        ("compression.min_value_bytes", "63..=65,536"),
        ("compression.min_value_bytes", "64..=65,535"),
        ("compression.threads", "1..=17"),
        ("compression.threads", "2..=16"),
        ("value_layout", "`Runs`, or `max_back` 1..=17"),
        ("value_layout", "`Runs`, or `max_back` 2..=16"),
        ("compression.decoder_contexts", "1..=65"),
        ("old_version_inline_max", "0..=2,048"),
        ("old_version_inline_max", "1..=inline_value_max"),
    ] {
        let t = with_range(&good, field, wrong);
        let p = check_ranges(&t);
        assert!(
            p.iter().any(|m| m.contains(field)),
            "{field}: {wrong} was not caught: {p:?}"
        );
    }
    // A bound past the type: 256 does not fit a u8 field.
    let wide = with_range(&good, "key_page_share", "0..=256");
    assert!(check_ranges(&wide).iter().any(|m| m.contains("type")));
    // Missing words.
    let p = check_ranges(&with_range(&good, "lean_pages", "flag"));
    assert!(p.iter().any(|m| m.contains("bool")), "{p:?}");
}

#[test]
fn selftest_find_range_and_numbers() {
    assert_eq!(find_range("`0..=2,048`"), Some((0, Hi::Num(2048))));
    assert_eq!(
        find_range("1..=64; 1 = always read"),
        Some((1, Hi::Num(64)))
    );
    assert_eq!(
        find_range("0..=inline_value_max"),
        Some((0, Hi::Sym("inline_value_max".into())))
    );
    assert_eq!(
        find_range("`Runs`, or `max_back` 1..=16"),
        Some((1, Hi::Num(16)))
    );
    assert_eq!(find_range("none"), None);
    assert_eq!(parse_num("64..=65"), Some((64, "..=65")));
    assert_eq!(parse_num("65,536"), Some((65536, "")));
    assert_eq!(parse_num("16, 17"), Some((16, ", 17")));
    assert_eq!(parse_num("1_024 x"), Some((1024, " x")));
    assert_eq!(numbers("1M keys, 10M keys"), ["1", "10"]);
    assert_eq!(numbers("638.96 B per key = 1.0532x"), ["638.96", "1.0532"]);
    assert_eq!(numbers("1,024 and 17."), ["1,024", "17"]);
    assert!(numbers("i15 LZ4 x86 H1 R23 §I.7.3 gh-all v1.2 q-3 C9b").is_empty());
}

#[test]
fn selftest_source_tags() {
    // A tagged sentence, tag before the full stop; a tag after it.
    assert_clean(
        "tagged",
        check_tags("Size is 638.96 B per key [i15]. Fine."),
    );
    assert_clean("tag after", check_tags("Size is 638.96 B per key. [i15]"));
    assert_clean(
        "two tags",
        check_tags("About 3x [i15, i16] and 4 [slice 060][model]."),
    );
    assert_clean(
        "not measured",
        check_tags("Gets take 12 reads [not measured]."),
    );
    // An untagged number; a second sentence with its own number.
    let p = check_tags("Size is 638.96 B per key [i15]. And 17 pages.");
    assert_eq!(p.len(), 1, "{p:?}");
    assert!(
        p[0].contains("17") && p[0].contains("no source tag"),
        "{p:?}"
    );
    // The tag of another sentence does not count.
    assert_eq!(check_tags("A 5 here. [i15] Then 6 there.").len(), 1);
    // An unknown tag, in any case.
    assert!(check_tags("Size 5 [i18].")[0].contains("unknown source tag"));
    assert!(check_tags("Size 5 [CE-ish].")[0].contains("unknown source tag"));
    assert!(check_tags("Size 5 [ce].")[0].contains("unknown source tag"));
    assert!(check_tags("Size 5 [model, guess].")[0].contains("unknown source tag"));
    // Links are not tags.
    assert_clean(
        "link",
        check_tags("See [the design](design/06.md) for words."),
    );
    // Exempt: code spans, headings, code blocks, identifiers.
    assert_clean(
        "exempt",
        check_tags(&md(&[
            "# Heading 1M",
            "",
            "Set `max_back` to `1..=16` and read the i15 notes on x86 and LZ4.",
            "",
            "```text",
            "numbers 1 2 3",
            "```",
        ])),
    );
    // A paragraph wraps; the sentence is the unit, not the line.
    assert_clean(
        "wrapped",
        check_tags(&md(&["A cold get reads 8", "pages [i15]."])),
    );
    assert_eq!(check_tags(&md(&["A cold get reads 8", "pages."])).len(), 1);
    // List items are units of their own.
    let p = check_tags(&md(&["- first 1 [i15]", "- second 2"]));
    assert_eq!(p.len(), 1, "{p:?}");
    assert!(p[0].starts_with("line 2"), "{p:?}");
    // Abbreviations do not end a sentence.
    assert_clean("e.g.", check_tags("Use it, e.g. at 4 pages [i15]."));
    // A table row is one unit; the defaults table's Default and Range
    // cells are exempt, its other cells are not.
    let table = md(&[
        "| Option | Default | Range | Evidence |",
        "|---|---|---|---|",
        "| `a` | 4 | 1..=16 | i15 at 8 |",
        "| `b` | 5 | 1..=8 | i15 at 8 [i15] |",
    ]);
    let p = check_tags(&table);
    assert_eq!(p.len(), 1, "{p:?}");
    assert!(p[0].starts_with("line 3"), "{p:?}");
    // Any other table is checked whole.
    let other = md(&["| Case | Value |", "|---|---|", "| a | 7 |"]);
    assert_eq!(check_tags(&other).len(), 1);
}

#[test]
fn selftest_sections_and_tables() {
    let r = md(&[
        "# T",
        "## Settings",
        "text",
        "### Sub",
        "more",
        "```",
        "## Not a heading",
        "```",
        "## Next",
        "after",
    ]);
    let s = section(&r, "Settings").unwrap();
    assert!(s.contains("more") && s.contains("Not a heading") && !s.contains("after"));
    assert!(section(&r, "Missing").is_err());
    let t = parse_tables(&good_table());
    assert_eq!(t.len(), 1);
    assert_eq!(t[0].rows.len(), OPTIONS.len());
    assert_eq!(defaults_columns(&t[0]), Some((0, 1, 2)));
    assert_eq!(cell_value("`None` (= same as `codec`)"), "None");
    assert_eq!(cell_value(" 12 "), "12");
    assert!(check_mentions("nothing").len() == MENTIONS.len());
    assert!(check_mentions(&MENTIONS.join(" ")).is_empty());
}

#[test]
fn selftest_examples_are_matched_verbatim() {
    let src = md(&[
        "// BEGIN EXAMPLE open_it",
        "example! { open_it {",
        "    let a = 1;",
        "    assert_eq!(a, 1);",
        "} }",
        "// END EXAMPLE open_it",
    ]);
    let doc = |body: &[&str], info: &str| {
        let mut v = vec![format!("```{info}")];
        v.extend(body.iter().map(|l| l.to_string()));
        v.push("```".to_string());
        v.join("\n")
    };
    let ok = doc(
        &["// example: open_it", "let a = 1;", "assert_eq!(a, 1);"],
        "rust",
    );
    assert_clean("match", check_examples(&ok, &src));
    // Indented in the doc: still a match.
    let indented = doc(
        &[
            "    // example: open_it",
            "    let a = 1;",
            "    assert_eq!(a, 1);",
        ],
        "rust",
    );
    assert_clean("indented", check_examples(&indented, &src));
    // Differs.
    let differs = doc(
        &["// example: open_it", "let a = 2;", "assert_eq!(a, 1);"],
        "rust",
    );
    let p = check_examples(&differs, &src);
    assert!(p.iter().any(|m| m.contains("differs")), "{p:?}");
    // No region, no doc block, wrong info, no name, none at all.
    let other = doc(&["// example: other", "let b = 1;"], "rust");
    let p = check_examples(&other, &src);
    assert!(
        p.iter().any(|m| m.contains("has no `BEGIN EXAMPLE other`")),
        "{p:?}"
    );
    assert!(p.iter().any(|m| m.contains("region `open_it`")), "{p:?}");
    let p = check_examples(&doc(&["// example: open_it"], "rust,ignore"), &src);
    assert!(p.iter().any(|m| m.contains("exactly `rust`")), "{p:?}");
    let p = check_examples(&doc(&["let a = 1;"], "rust"), &src);
    assert!(p.iter().any(|m| m.contains("must start with")), "{p:?}");
    let p = check_examples("only text, and a ```sh block is not rust", "");
    assert!(p.iter().any(|m| m.contains("no `rust` example")), "{p:?}");
    // Other languages are free.
    let p = check_examples(&format!("{ok}\n\n{}", doc(&["ls"], "sh")), &src);
    assert!(p.is_empty(), "{p:?}");
    // A broken region.
    let broken = md(&["// BEGIN EXAMPLE x", "let a = 1;", "// END EXAMPLE x"]);
    assert!(!check_examples(&ok, &broken).is_empty());
    let dup = format!("{src}\n{src}");
    assert!(
        check_examples(&ok, &dup)
            .iter()
            .any(|m| m.contains("two regions"))
    );
}

// ───────────────────────────── the example runner ─────────────────────────────

/// `example! { NAME { body } }` is `#[test] fn NAME() { body }`: the doc
/// examples are compiled and run as tests (section 4).
macro_rules! example {
    ($name:ident $body:block) => {
        #[test]
        fn $name() $body
    };
}

// The macro itself works (outside the region markers: not a doc example).
example! { macro_self_test {
    assert_eq!(1 + 1, 2);
} }

// The doc examples of COMPRESSION.md go below this line, each between its
// BEGIN and END marker comments (see section 4 of the module docs).

// BEGIN EXAMPLE settings
example! { settings {
    use std::path::Path;
    use std::sync::Arc;

    use gluon_storage::compress::Codec;
    use gluon_storage::db::ValueLayout;
    use gluon_storage::fs::SimFs;
    use gluon_storage::{Db, Options};

    let fs = Arc::new(SimFs::new());
    let dir = Path::new("/db");

    let mut options = Options::default();
    options.value_layout = ValueLayout::Interleaved { max_back: 4 };
    options.inline_value_max = 1024;
    options.lean_pages = true;
    options.compression.codec = Codec::Simdlz;
    // No reserve file, since this store lives in memory.
    options.reserve_bytes = Some(0);

    // Values that are long enough to be candidates, and repetitive.
    let key = |i: u32| format!("event{i:06}").into_bytes();
    let value = |i: u32| format!("{{\"id\":{i},\"type\":\"PushEvent\"}}").repeat(30);
    // How many values the store holds compressed.
    let compressed = |db: &Db| -> u64 {
        let report = db.verify().unwrap();
        assert_eq!(report.problems_total, 0);
        report.table_reports.iter().map(|t| t.packed_values).sum()
    };

    let db = Db::open(fs.clone(), dir, options.clone()).unwrap();
    for i in 0..1000 {
        db.put(&key(i), value(i).as_bytes()).unwrap();
    }
    db.compact_all().unwrap();
    assert_eq!(compressed(&db), 1000);
    assert!(db.stats().levels.iter().any(|l| l.packed_raw_bytes > 0));
    db.close().unwrap();

    // Turn compression off. The compressed tables stay readable.
    options.compression.codec = Codec::None;
    options.compression.bottommost_codec = None;
    let db = Db::open(fs.clone(), dir, options).unwrap();
    assert_eq!(db.get(&key(7)).unwrap(), Some(value(7).into_bytes()));

    // Convert: one write, here a delete of an unused key, then compact_all.
    db.delete(b"unused-key").unwrap();
    db.compact_all().unwrap();
    assert_eq!(compressed(&db), 0);
    assert_eq!(db.get(&key(7)).unwrap(), Some(value(7).into_bytes()));
    db.close().unwrap();
} }
// END EXAMPLE settings
