//! Whole stores written by the code of format 1.0, committed under
//! `tests/golden_stores/1.0/`, which every 1.x release must read (FORMAT.md
//! section 7.3).
//!
//! `1.0/<name>/` is a store directory; `1.0/<name>.expected` is what it must
//! hold, one line per key: `k<key in hex> <value length> <XXH3-64 of the
//! value>`, or `k<key in hex> -` for a key that must be absent (deleted, or
//! in the record a crash cut). [`Script`]'s model wrote it, not the engine.
//!
//! **Once written, the files are never written again.** If a test here fails,
//! the code is wrong. A later format gets a directory of its own beside
//! `1.0`. (A store from before the format was settled is in
//! `golden_stores/refused/`: see `old_format_refused.rs`.)
//!
//! What is not as a real store on a disk:
//!
//! - `LOCK` is made by the writer: `SimFs` keeps its locks in memory and
//!   makes no file, `StdFs` makes this empty one.
//! - `RESERVE` is 4 KiB in `default` and absent elsewhere, not the default
//!   256 MiB. Nothing recreates it: its size has no meaning, its content is
//!   never read and it may be absent (FORMAT.md section 2).
//! - The torn record of `log_only` is cut by the writer, in its middle.

mod audit_util;
mod bg_util;
mod bless_util;
mod cc_util;
mod cd_util;
mod ce_util;
mod fmta_util;
mod repair_util;
mod verify_util;

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use audit_util::{tree, tree_diff, wal_header_key, wal_records, wal_reseal, wal_store_key};
use gluon_simd::SimdLevel;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::page::ValueKind;
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::verify::ProblemKind;
use gluon_storage::{Db, Error, IterOptions, Options, WriteBatch};
use verify_util::{TableInfo, arc, dir, live_segments, open, reseal, rewrite, sim_tables};

const NAMES: [&str; 6] = [
    "runs",
    "default",
    "range_deletes",
    "large",
    "log_only",
    "repaired",
];

/// XXH3-64 over every file of `1.0/` ([`frozen_hash`]), 0 until
/// [`write_the_golden_stores`] has written them. **Never change it** then:
/// not when a test fails, not when the writer's output changes. Stores of a
/// later format go in a new version directory with a hash of their own.
const FROZEN_1_0: u64 = 0x2a9e_fa8e_c3f6_8a55;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden_stores/1.0")
}

fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

// ───────────────────────────── expected contents ─────────────────────────────

/// A value as its length and hash; `None`: no such key.
type Digest = Option<(usize, u64)>;
type Expected = BTreeMap<Vec<u8>, Digest>;

fn digest(v: &[u8]) -> (usize, u64) {
    (v.len(), xxh3(v, 0))
}

fn encode_expected(e: &Expected) -> String {
    let mut s = String::new();
    for (k, d) in e {
        s.push('k');
        k.iter().for_each(|b| s.push_str(&format!("{b:02x}")));
        match d {
            Some((len, h)) => s.push_str(&format!(" {len} {h:016x}\n")),
            None => s.push_str(" -\n"),
        }
    }
    s
}

fn decode_expected(s: &str) -> Expected {
    let line = |l: &str| {
        let f: Vec<&str> = l.split(' ').collect();
        let hex = f[0].strip_prefix('k').expect("a key");
        let key = (0..hex.len() / 2)
            .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("hex"))
            .collect();
        let d = (f[1] != "-").then(|| {
            let hash = u64::from_str_radix(f[2], 16).expect("a hash");
            (f[1].parse().expect("a length"), hash)
        });
        (key, d)
    };
    s.lines().map(line).collect()
}

// ───────────────────────────── the committed files ─────────────────────────────

/// Every file under `at`, by its path from `at` with `/` between names.
/// Dot files are not the store's (a file manager's, for example).
fn files(at: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    let mut stack = vec![(at.to_path_buf(), String::new())];
    while let Some((d, prefix)) = stack.pop() {
        let list = std::fs::read_dir(&d).unwrap_or_else(|e| {
            panic!(
                "{}: {e} (`write_the_golden_stores` writes the stores)",
                d.display()
            )
        });
        for f in list {
            let f = f.expect("a directory entry");
            let name = f.file_name().into_string().expect("a UTF-8 name");
            if name.starts_with('.') {
                continue;
            }
            if f.file_type().expect("a file type").is_dir() {
                stack.push((f.path(), format!("{prefix}{name}/")));
            } else {
                let b = std::fs::read(f.path()).expect("read");
                out.insert(format!("{prefix}{name}"), b);
            }
        }
    }
    out
}

fn frozen_hash(files: &BTreeMap<String, Vec<u8>>) -> u64 {
    let mut all = Vec::new();
    for (name, b) in files {
        all.extend_from_slice(name.as_bytes());
        all.push(0);
        all.extend_from_slice(&(b.len() as u64).to_le_bytes());
        all.extend_from_slice(b);
    }
    xxh3(&all, 0)
}

/// Store `name` on a `SimFs`, every byte durable, and what it must hold.
fn load(name: &str) -> (SimFs, Expected) {
    let fs = SimFs::new();
    // Past every nonce the writer drew, as a new process's would be.
    for _ in 0..10_000 {
        fs.nonce();
    }
    for (file, b) in files(&root().join(name)) {
        let p = dir().join(file);
        fs.create_dir_all(p.parent().unwrap()).expect("create_dir");
        put_file(&fs, &p, &b);
    }
    let e = std::fs::read_to_string(root().join(format!("{name}.expected"))).expect("expected");
    (fs, decode_expected(&e))
}

/// Creates `p` with `b`, durably.
fn put_file(fs: &SimFs, p: &Path, b: &[u8]) {
    let mut f = fs.create(p).expect("create");
    f.append(b).expect("append");
    f.sync().expect("sync");
    drop(f);
    fs.sync_dir(p.parent().unwrap()).expect("sync_dir");
}

/// Today's defaults, on the caller's thread and with no `RESERVE`: what a
/// 1.x user opens a 1.0 store with.
fn opts() -> Options {
    let mut o = Options::default();
    o.background = Background::Inline;
    o.reserve_bytes = Some(0);
    o
}

fn ro_opts() -> Options {
    let mut o = opts();
    o.read_only = true;
    o
}

// ───────────────────────────── reading ─────────────────────────────

fn scan(db: &Db, reverse: bool, what: &str) -> Vec<(Vec<u8>, Digest)> {
    let mut it = db.iter(IterOptions::default()).expect("iter");
    let first = if reverse {
        it.seek_to_last()
    } else {
        it.seek_to_first()
    };
    first.unwrap_or_else(|e| panic!("{what}: seek: {e}"));
    let mut out = Vec::new();
    while it.valid() {
        let k = it.key().expect("a key").to_vec();
        let v = it.value().map(digest);
        assert!(v.is_some(), "{what}: the value of {k:02x?} does not read");
        out.push((k, v));
        let step = if reverse { it.prev() } else { it.next() };
        step.unwrap_or_else(|e| panic!("{what}: step: {e}"));
    }
    out
}

/// Every get, a scan each way and a verify give `want`.
fn check(db: &Db, want: &Expected, what: &str) {
    for (k, d) in want {
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{what}: get {k:02x?}: {e}"));
        assert_eq!(got.as_deref().map(digest), *d, "{what}: get {k:02x?}");
    }
    let mut live: Vec<(Vec<u8>, Digest)> = want
        .iter()
        .filter(|(_, d)| d.is_some())
        .map(|(k, d)| (k.clone(), *d))
        .collect();
    let got = scan(db, false, what);
    assert!(got == live, "{what}: the forward scan differs");
    live.reverse();
    let got = scan(db, true, what);
    assert!(got == live, "{what}: the reverse scan differs");
    let r = verify_util::verify(db);
    assert!(
        r.is_clean() && r.bad.is_empty(),
        "{what}: {}",
        verify_util::show(&r)
    );
}

fn check_reads(name: &str, fs: &SimFs, want: &Expected) {
    let f = fs.fork();
    let before = tree(&f, dir());
    let what = format!("{name}, read-only");
    let db = open(&f, ro_opts()).unwrap_or_else(|e| panic!("{what}: open: {e}"));
    check(&db, want, &what);
    drop(db);
    let changed = tree_diff(&before, &tree(&f, dir()));
    assert_eq!(changed, None, "{what}: files changed");

    let what = format!("{name}, read-write");
    let db = open(&f, opts()).unwrap_or_else(|e| panic!("{what}: open: {e}"));
    check(&db, want, &what);
    db.close().unwrap_or_else(|e| panic!("{what}: close: {e}"));
}

/// Every store reads as it must at every SIMD level: one child process per
/// level, as the level is fixed per process.
#[test]
fn every_store_reads_at_every_simd_level() {
    const CHILD: &str = "GLUON_GOLDEN_STORES_CHILD";
    if std::env::var_os(CHILD).is_some() {
        let want = std::env::var("GLUON_SIMD").expect("a level");
        assert_eq!(gluon_simd::kernels().level().name(), want);
        for name in NAMES {
            let (fs, e) = load(name);
            check_reads(name, &fs, &e);
        }
        println!("GOLDEN_STORES_READ {}", NAMES.len());
        return;
    }
    let exe = std::env::current_exe().expect("current_exe");
    for level in SimdLevel::available() {
        let out = std::process::Command::new(&exe)
            .args([
                "every_store_reads_at_every_simd_level",
                "--exact",
                "--nocapture",
            ])
            .env("GLUON_SIMD", level.name())
            .env(CHILD, "1")
            .output()
            .expect("run the child");
        let stdout = String::from_utf8_lossy(&out.stdout);
        assert!(
            out.status.success() && stdout.contains("GOLDEN_STORES_READ 6"),
            "at GLUON_SIMD={}:\n{stdout}\n{}",
            level.name(),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// The store can be written, flushed, compacted into this build's own
/// tables and reopened, and nothing in `lost/` goes.
fn check_lives_on(name: &str, fs: &SimFs, want: &Expected) {
    let (fs, mut want) = (fs.fork(), want.clone());
    let lost = tree(&fs, &dir().join("lost"));
    let live: Vec<Vec<u8>> = want
        .iter()
        .filter(|(_, d)| d.is_some())
        .map(|(k, _)| k.clone())
        .collect();
    let n = live.len();
    assert!(n >= 8, "{name}: {n} live keys");
    let v = noise(0x11FE, 3_000);
    let ops = [
        Op::Put(live[n / 4].clone(), v.clone()),
        Op::Del(live[n / 4 + 1].clone()),
        Op::Range(live[n / 2].clone(), Some(live[n / 2 + 2].clone())),
        Op::Put(b"new in a later release".to_vec(), v.repeat(3)),
    ];
    let db = open(&fs, opts()).unwrap_or_else(|e| panic!("{name}: open: {e}"));
    db.write(&batch(&ops), true).expect("write");
    for o in &ops {
        o.apply(&mut want, digest);
    }
    check(&db, &want, &format!("{name}, written"));
    db.flush().unwrap_or_else(|e| panic!("{name}: flush: {e}"));
    db.compact_all()
        .unwrap_or_else(|e| panic!("{name}: compact_all: {e}"));
    db.close().unwrap_or_else(|e| panic!("{name}: close: {e}"));
    let ts = sim_tables(&fs);
    assert_eq!(
        levels(&ts).len(),
        1,
        "{name}: compact_all left {}",
        repair_util::shape(&ts)
    );
    let db = open(&fs, opts()).unwrap_or_else(|e| panic!("{name}: reopen: {e}"));
    check(&db, &want, &format!("{name}, compacted"));
    db.close().unwrap_or_else(|e| panic!("{name}: close: {e}"));
    let now = tree(&fs, &dir().join("lost"));
    for (p, b) in &lost {
        assert!(now.get(p) == Some(b), "{name}: {} went", p.display());
    }
}

/// See [`check_lives_on`].
#[test]
fn every_store_lives_on() {
    for name in NAMES {
        let (fs, want) = load(name);
        check_lives_on(name, &fs, &want);
    }
}

/// A checkpoint of every store holds what the store holds:
/// range deletes, large values, dictionaries, a log and no table.
#[test]
fn a_checkpoint_of_every_store_holds_it() {
    let copy = Path::new("/copy");
    for name in NAMES {
        let (fs, want) = load(name);
        let db = open(&fs, opts()).unwrap_or_else(|e| panic!("{name}: open: {e}"));
        db.checkpoint(copy)
            .unwrap_or_else(|e| panic!("{name}: checkpoint: {e}"));
        check(&db, &want, &format!("{name}, after a checkpoint"));
        drop(db);
        for o in [ro_opts(), opts()] {
            let what = format!("{name}, copy, read_only {}", o.read_only);
            let db = Db::open(arc(&fs), copy, o).unwrap_or_else(|e| panic!("{what}: open: {e}"));
            check(&db, &want, &what);
        }
    }
}

/// See the module docs: the files are frozen, and each store still is what
/// its name says.
#[test]
fn the_stores_are_frozen_and_hold_what_they_are_for() {
    let all = files(&root());
    for name in NAMES {
        check_purpose(name, &load(name).0);
    }
    let uuids: BTreeSet<[u8; 16]> = NAMES
        .iter()
        .map(|n| repair_util::store_uuid(&load(n).0))
        .collect();
    assert_eq!(uuids.len(), NAMES.len(), "two stores share a UUID");
    let bytes: usize = all.values().map(Vec::len).sum();
    assert!(bytes < 2 << 20, "{bytes} B, over the 2 MiB target");
    let hash = frozen_hash(&all);
    assert_eq!(
        hash,
        FROZEN_1_0,
        "a file of tests/golden_stores/1.0 changed, came or went: restore it, never the hash \
         ({hash:#018x}); files: {:?}",
        all.keys().collect::<Vec<_>>()
    );
}

// ───────────────────────────── what each store is for ─────────────────────────────

fn levels(ts: &[TableInfo]) -> BTreeSet<usize> {
    ts.iter().map(|t| t.level).collect()
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes(b[at..at + 2].try_into().unwrap())
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// The kinds of `t`'s entries, with their dictionary slots.
fn kinds(fs: &SimFs, t: &TableInfo) -> Vec<(ValueKind, u16)> {
    ce_util::entries(&arc(fs), t, &t.name)
        .iter()
        .map(|e| (e.kind, e.dict))
        .collect()
}

/// The first operation of each good record of the live log, from the byte
/// that names it.
fn log_ops(fs: &SimFs) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for (_, b) in live_segments(&arc(fs), dir()) {
        for (at, end) in wal_records(&b) {
            out.push(b[at + 36..end - 8].to_vec());
        }
    }
    out
}

/// Asserts that the store has the parts it was made for, from its bytes: a
/// store without them would pass every other test for nothing.
fn check_purpose(name: &str, fs: &SimFs) {
    let ts = sim_tables(fs);
    let missing = std::cell::RefCell::new(Vec::new());
    let has = |what: &str, ok: bool| {
        if !ok {
            missing.borrow_mut().push(what.to_owned());
        }
    };
    let uuid = repair_util::store_uuid(fs);
    let segs = live_segments(&arc(fs), dir());
    for (seg, b) in &segs {
        let ours = wal_header_key(b) == wal_store_key(&uuid);
        has(&format!("store key in {seg}"), ours);
    }
    has("LOCK", fs.exists(&dir().join("LOCK")));
    let deepest = || ts.iter().max_by_key(|t| t.level).expect("a table");
    match name {
        "runs" => {
            has("three levels", levels(&ts).len() == 3);
            let plain = |t: &TableInfo| {
                let f = &t.footer;
                f.ilv_map_pages == 0 && f.codec.codec_mask == 0 && f.min_seq > 0
            };
            has("runs layout without a codec", ts.iter().all(plain));
            let kinds: Vec<_> = ts.iter().flat_map(|t| kinds(fs, t)).collect();
            for k in [ValueKind::Inline, ValueKind::Tombstone, ValueKind::Run] {
                has(&format!("{k:?}"), kinds.contains(&(k, 0)));
            }
            has("index of two levels", deepest().footer.index_levels >= 2);
            let old = |t: &TableInfo| t.footer.entries > t.footer.distinct_keys;
            has("key with two versions", ts.iter().any(old));
            has("live log", !log_ops(fs).is_empty());
        }
        "default" => {
            has("three levels", levels(&ts).len() == 3);
            has("get maps", ts.iter().all(|t| t.footer.ilv_map_pages > 0));
            let t = deepest();
            has("dictionary", t.footer.codec.dicts.len() == 1);
            has("codec bit", t.footer.codec.codec_mask == 1 << 4);
            has("sequence number 0", t.footer.min_seq == 0);
            let kinds = kinds(fs, t);
            // Kind 5 is a compressed value in a value page.
            for k in [
                (ValueKind::PackedValue, 1),
                (ValueKind::PackedRun, 1),
                (ValueKind::Run, 0),
                (ValueKind::Inline, 0),
            ] {
                has(&format!("{k:?}"), kinds.contains(&k));
            }
            let pages: Vec<_> = cc_util::key_pages(t).iter().map(|&p| t.page(p)).collect();
            let flag = |b: &[u8], bit: u32| u16_at(b, 0x02) & 1 << bit != 0;
            has(
                "page without a vend column",
                pages.iter().any(|b| flag(b, 8)),
            );
            let shares = |b: &[u8]| {
                let ilv = usize::from(u16_at(b, 0x2C)) + 4 * usize::from(u16_at(b, 0x04));
                flag(b, 6) && u16_at(b, ilv + 4) != 0
            };
            has("shared value page", pages.iter().any(|b| shares(b)));
            has("live log", !log_ops(fs).is_empty());
            has("RESERVE", fs.exists(&dir().join("RESERVE")));
        }
        "range_deletes" => {
            // Whether `[start, end)` at `seq` hides an older entry of a table
            // below `level`.
            let covers = |start: &[u8], end: Option<&[u8]>, seq: u64, level: Option<usize>| {
                ts.iter()
                    .filter(|t| level.is_none_or(|l| t.level > l))
                    .flat_map(|t| ce_util::entries(&arc(fs), t, &t.name))
                    .any(|e| {
                        e.key.as_slice() >= start
                            && end.is_none_or(|x| e.key.as_slice() < x)
                            && e.seq < seq
                            && e.kind != ValueKind::Tombstone
                    })
            };
            let l0: Vec<&TableInfo> = ts.iter().filter(|t| t.level == 0).collect();
            let frags: Vec<_> = l0.iter().flat_map(|t| repair_util::fragments(t)).collect();
            let bounded =
                |f: &repair_util::Frag| f.1.is_some() && covers(&f.0, f.1.as_deref(), f.2, Some(0));
            has(
                "L0 range delete over older data below",
                frags.iter().any(bounded),
            );
            let open_end =
                |f: &repair_util::Frag| f.1.is_none() && covers(&f.0, None, f.2, Some(0));
            has(
                "range delete without an end over older data",
                frags.iter().any(open_end),
            );
            let below = |t: &TableInfo| t.level > 0 && t.footer.rd.is_some();
            has("range delete below L0", ts.iter().any(below));
            let only = |t: &&TableInfo| t.footer.entries == 0 && t.footer.rd.is_some();
            has("table of range deletes only", l0.iter().any(only));
            // `u8` 3, keyspace, two lengths below 128, start, end.
            let in_log = |op: &Vec<u8>| {
                let (s, e) = (4 + usize::from(op[2]), usize::from(op[3]));
                op[0] == 3 && covers(&op[4..s], Some(&op[s..s + e]), u64::MAX, None)
            };
            has(
                "range delete in the log over table data",
                log_ops(fs).iter().any(in_log),
            );
        }
        "large" => {
            let t = deepest();
            let at = t.footer.large_first;
            let (id, seed) = (t.identity().object_id, t.identity().seed());
            has(
                "directory page",
                t.footer.large_pages > 0
                    && fmta_util::sealed(&t.page(at), at, id, seed, 5)
                    && u64_at(&t.page(at), 8) != 0,
            );
            let es = ce_util::entries(&arc(fs), t, &t.name);
            let of = |k, len| es.iter().any(|e| e.kind == k && e.bytes.len() == len);
            has("smallest large value", of(ValueKind::Large, 65_537));
            has(
                "large value of three segments",
                of(ValueKind::Large, 140_000),
            );
            has("largest separate value", of(ValueKind::Run, 65_536));
            has("small separate value", of(ValueKind::Run, 1_100));
        }
        "log_only" => {
            has("absence of tables", ts.is_empty());
            has("two segments", segs.len() == 2);
            let path = |i: usize| dir().join("wal").join(&segs[i].0);
            let (a, b) = (&segs[0].1, &segs[1].1);
            let end = |b: &[u8]| wal_records(b).last().map_or(0, |r| r.1);
            has(
                "link from the second segment to the end of the first",
                u64_at(b, 0x18) == audit_util::wal_segment_number(&path(0))
                    && u64_at(b, 0x20) == a.len() as u64
                    && end(a) == a.len(),
            );
            let torn = b.len() - end(b);
            has("torn tail after good records", end(b) > 0 && torn > 32);
        }
        "repaired" => {
            let lost = repair_util::lost_files(fs);
            let of = |ext: &str| lost.keys().filter(|n| n.ends_with(ext)).count();
            has("replaced tables in lost/", of(".gtb") >= 2);
            has("replaced segment in lost/", of(".log") >= 1);
            has(
                "one level, as a repair writes",
                levels(&ts).len() == 1 && deepest().level > 0,
            );
        }
        _ => panic!("no purpose for {name}"),
    }
    let missing = missing.into_inner();
    assert!(
        missing.is_empty(),
        "{name}: missing {missing:?}; {}",
        repair_util::shape(&ts)
    );
}

// ───────────────────────────── newer stores ─────────────────────────────

struct Newer {
    store: &'static str,
    what: &'static str,
    path: PathBuf,
    bytes: Vec<u8>,
    /// The value (or, in a flags field, the bit) the refusal must name;
    /// `None`: not pinned.
    found: Option<u64>,
    /// An open reads the field. If not, a get of the empty key does.
    at_open: bool,
}

/// One store for each field of FORMAT.md section 7.1 and each row of 7.2, the
/// field raised to a value this build does not know and every checksum over
/// it recomputed.
fn newer(stores: &BTreeMap<&'static str, (SimFs, Expected)>) -> Vec<Newer> {
    let seed_file = u64::from_le_bytes(*b"GLNFILE-");
    let put64 = |b: &mut [u8], at: usize, v: u64| b[at..at + 8].copy_from_slice(&v.to_le_bytes());
    let mut out = Vec::new();
    let mut add = |store, what, path: &Path, bytes, found, at_open| {
        out.push(Newer {
            store,
            what,
            path: path.to_path_buf(),
            bytes,
            found,
            at_open,
        });
    };

    let mut b = b"GLUONSTORE-2 7\n".to_vec();
    let line = format!("{:016x}\n", xxh3(&b, seed_file));
    b.extend_from_slice(line.as_bytes());
    let current = dir().join("CURRENT");
    add("runs", "CURRENT form", &current, b, None, true);

    // The manifest: the header, then the first record, a snapshot.
    for (store, what, at, v) in [
        ("large", "manifest version", 0x08, 3),
        ("repaired", "manifest required feature", 0x0C, 1),
        ("range_deletes", "manifest record type", 64 + 0x04, 2),
        ("default", "manifest edit tag", 64 + 0x20, 9),
    ] {
        let fs = &stores[store].0;
        let c = fs.read_all(&current).expect("CURRENT");
        let path = dir().join(std::str::from_utf8(&c[..25]).expect("CURRENT"));
        let mut b = fs.read_all(&path).expect("the manifest");
        b[at] = v;
        let h = xxh3(&b[..0x38], seed_file);
        put64(&mut b, 0x38, h);
        let end = 96 + u32_at(&b, 64) as usize;
        let h = xxh3(&b[64..80], u64_at(&b, 0x18));
        put64(&mut b, 80, h);
        let h = xxh3(&b[96..end], h);
        put64(&mut b, 88, h);
        add(store, what, &path, b, Some(u64::from(v)), true);
    }

    // The log: a segment's header, and in a record (the second of the first
    // segment, the last good one of the tail) the header and the first
    // operation.
    let fs = &stores["log_only"].0;
    for (seg, what, record, at, v) in [
        (0, "segment version", false, 0x08, 3),
        (1, "segment flags", false, 0x0C, 1),
        (0, "record version", true, 0x04, 3),
        (1, "record kind", true, 0x05, 2),
        (0, "record flags", true, 0x06, 1),
        (1, "log operation", true, 0x24, 4),
        (0, "log keyspace", true, 0x25, 1),
    ] {
        let (name, mut b) = live_segments(&arc(fs), dir()).swap_remove(seg);
        let path = dir().join("wal").join(name);
        let recs = wal_records(&b);
        let rec = if seg == 0 {
            recs[1]
        } else {
            recs[recs.len() - 1]
        };
        b[at + if record { rec.0 } else { 0 }] = v;
        wal_reseal(&path, &mut b);
        add("log_only", what, &path, b, Some(u64::from(v)), true);
    }
    // A whole record, its body one byte over this build's limit, which is
    // not a later version's.
    let (name, mut b) = live_segments(&arc(fs), dir()).swap_remove(1);
    let path = dir().join("wal").join(name);
    let at = wal_records(&b).last().expect("a record").0;
    let body = gluon_storage::wal::MAX_BODY_LEN + 1;
    b.resize(at + 36 + body + 8, 0);
    b[at..at + 4].copy_from_slice(&u32::try_from(body).unwrap().to_le_bytes());
    b[at + 4] = 3;
    wal_reseal(&path, &mut b);
    let what = "record version, body over the limit";
    add("log_only", what, &path, b, Some(3), true);

    // The deepest table: its footer, its first index page, its first key
    // page.
    for (store, what, page, at, v, flags) in [
        ("default", "footer version", 'f', 0x08, 4, false),
        ("default", "footer flags", 'f', 0x0C, 16, true),
        ("default", "footer codec_mask", 'f', 0xF1, 4, true),
        ("default", "footer codec", 'f', 0xFF5, 2, false),
        ("runs", "index page layout", 'i', 0x00, 3, false),
        ("runs", "index page flags", 'i', 0x03, 2, true),
        ("runs", "index page codec", 'i', 0xFF5, 2, false),
        ("default", "key page layout", 'k', 0x00, 3, false),
        ("default", "key page flags", 'k', 0x03, 2, true),
        ("default", "key page codec", 'k', 0xFF5, 2, false),
    ] {
        let ts = sim_tables(&stores[store].0);
        let t = ts.iter().max_by_key(|t| t.level).expect("a table");
        let p = match page {
            'f' => t.footer_page(),
            'i' => t.index_pages().start,
            _ => 0,
        };
        let mut b = t.bytes.clone();
        let sealed = &mut b[p as usize * 4096..][..4096];
        sealed[at] = if flags { sealed[at] | v } else { v };
        reseal(sealed, t.identity().seed());
        // The page flags are a `u16` at 0x02: 0x03 is its high byte.
        let found = if flags && at == 0x03 {
            u64::from(v) << 8
        } else {
            u64::from(v)
        };
        add(store, what, &t.path, b, Some(found), page != 'k');
    }
    out
}

/// Why `r` is not the refusal `c` wants, if it is not.
fn refusal<T>(c: &Newer, r: gluon_storage::Result<T>) -> Option<String> {
    match r {
        Err(Error::UnsupportedVersion { path, found, .. })
            if path == c.path && c.found.is_none_or(|v| found & v == v) =>
        {
            None
        }
        Err(e) => Some(format!("{e:?}")),
        Ok(_) => Some("accepted".to_owned()),
    }
}

/// A store with a newer value in any field FORMAT.md section 7.1 keeps for one is
/// refused as newer by every open, by verify and by repair, and stays as it
/// was, byte for byte.
fn check_newer(stores: &BTreeMap<&'static str, (SimFs, Expected)>) {
    let mut bad = Vec::new();
    for c in newer(stores) {
        let clean = &stores[c.store].0;
        let fs = clean.fork();
        rewrite(&fs, &c.path, &c.bytes);
        let before = tree(&fs, dir());
        let mut run = |how: &str, f: &dyn Fn(&SimFs) -> Option<String>| {
            let fs = fs.fork();
            let why = f(&fs);
            let changed = tree_diff(&before, &tree(&fs, dir()));
            for x in why.into_iter().chain(changed) {
                bad.push(format!("{}, {}: {how}: {x}", c.store, c.what));
            }
        };
        if c.at_open {
            run("open", &|fs| refusal(&c, open(fs, opts())));
            run("read-only open", &|fs| refusal(&c, open(fs, ro_opts())));
        } else {
            run("get", &|fs| {
                let db = open(fs, ro_opts()).expect("an open reads no key page");
                refusal(&c, db.get(b""))
            });
        }
        for rebuild in [false, true] {
            let mut o = RepairOptions::new(opts());
            o.rebuild_manifest = rebuild;
            run(&format!("repair, rebuild {rebuild}"), &|fs| {
                refusal(&c, repair(arc(fs), dir(), &o))
            });
        }
        // Verify needs an open store, and reads its tables, and its log up
        // to the synced end the open found: not a record put there since
        // that ends past it.
        let name = c.path.file_name().unwrap().to_str().unwrap();
        let grew = c.bytes.len() > clean.read_all(&c.path).expect("the file").len();
        if !grew && (name.ends_with(".gtb") || name.ends_with(".log")) {
            let fs = clean.fork();
            let db = open(&fs, ro_opts()).expect("open");
            rewrite(&fs, &c.path, &c.bytes);
            let r = verify_util::verify(&db);
            drop(db);
            let one = r.problems.len() == 1
                && r.problems[0].file.ends_with(name)
                && r.problems[0].kind == ProblemKind::UnsupportedVersion;
            if !one {
                let r = verify_util::show(&r);
                bad.push(format!("{}, {}: verify: {r}", c.store, c.what));
            }
            if let Some(x) = tree_diff(&before, &tree(&fs, dir())) {
                bad.push(format!("{}, {}: verify: {x}", c.store, c.what));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// See [`check_newer`].
#[test]
fn a_newer_store_is_refused_and_untouched() {
    check_newer(&NAMES.map(|n| (n, load(n))).into());
}

// ───────────────────────────── the writer ─────────────────────────────

fn noise(seed: u64, len: usize) -> Vec<u8> {
    verify_util::fill(seed, len)
}

fn k(i: u64) -> Vec<u8> {
    format!("key{i:05}").into_bytes()
}

/// The value of key `i` in round `round`: incompressible; 3,000 or 700 bytes
/// for some keys, else 20 to 199.
fn val(i: u64, round: u64) -> Vec<u8> {
    let len = match (round, i % 16) {
        (0, 7) => 3_000,
        (_, 3 | 11) => 700,
        _ => 20 + (i * 7 + round) % 180,
    };
    noise(i << 8 | round, len as usize)
}

#[derive(Debug, Clone)]
enum Op {
    Put(Vec<u8>, Vec<u8>),
    Del(Vec<u8>),
    Range(Vec<u8>, Option<Vec<u8>>),
}

impl Op {
    /// The model: what the operation does to a map, no engine asked.
    fn apply<V>(&self, m: &mut BTreeMap<Vec<u8>, Option<V>>, of: impl Fn(&[u8]) -> V) {
        match self {
            Op::Put(k, v) => drop(m.insert(k.clone(), Some(of(v)))),
            Op::Del(k) => drop(m.insert(k.clone(), None)),
            Op::Range(s, e) => m
                .iter_mut()
                .filter(|(k, _)| *k >= s && e.as_ref().is_none_or(|e| *k < e))
                .for_each(|(_, v)| *v = None),
        }
    }
}

fn batch(ops: &[Op]) -> WriteBatch {
    let mut b = WriteBatch::new();
    for o in ops {
        match o {
            Op::Put(k, v) => b.put(k, v),
            Op::Del(k) => b.delete(k),
            Op::Range(s, e) => b.delete_range(s, e.as_deref()),
        };
    }
    b
}

fn puts(keys: impl IntoIterator<Item = u64>, round: u64) -> Vec<Op> {
    keys.into_iter()
        .map(|i| Op::Put(k(i), val(i, round)))
        .collect()
}

fn dels(keys: impl IntoIterator<Item = u64>) -> Vec<Op> {
    keys.into_iter().map(|i| Op::Del(k(i))).collect()
}

/// The empty key, the greatest key, and an empty value.
fn edges() -> Vec<Op> {
    vec![
        Op::Put(Vec::new(), b"the empty key".to_vec()),
        Op::Put(vec![0xFF; 1_024], b"the greatest key".to_vec()),
        Op::Put(b"an empty value".to_vec(), Vec::new()),
    ]
}

/// A store being written, and its model.
struct Script {
    fs: SimFs,
    opts: Options,
    db: Db,
    want: Expected,
}

impl Script {
    /// Store number `i`: its nonces, and so its UUID, are its own.
    fn new(i: u64, mut opts: Options) -> Script {
        let fs = SimFs::new();
        for _ in 0..i * 1_000 {
            fs.nonce();
        }
        opts.background = Background::Inline;
        // L2 holds what the first round writes, L1 and L0 the later ones.
        opts.level_base_bytes = 96 << 10;
        let db = open(&fs, opts.clone()).expect("writer: open");
        Script {
            fs,
            opts,
            db,
            want: Expected::new(),
        }
    }

    fn write(&mut self, ops: &[Op]) {
        self.db.write(&batch(ops), true).expect("writer: write");
        for o in ops {
            o.apply(&mut self.want, digest);
        }
    }

    fn flush(&self) {
        self.db.flush().expect("writer: flush");
    }

    /// Closes the store; its files are then complete.
    fn close(self) -> (SimFs, Options, Expected) {
        self.db.close().expect("writer: close");
        let lock = dir().join("LOCK");
        assert!(!self.fs.exists(&lock), "SimFs makes a LOCK now");
        put_file(&self.fs, &lock, b"");
        (self.fs, self.opts, self.want)
    }
}

fn no_reserve(mut o: Options) -> Options {
    o.reserve_bytes = Some(0);
    o
}

fn write_runs() -> (SimFs, Expected) {
    let mut s = Script::new(1, no_reserve(Options::legacy_runs()));
    let mut ops = edges();
    ops.extend(puts(0..300, 0));
    // Long keys, for an index of two levels.
    ops.extend((0..16).map(|i| {
        let key = [format!("long{i:02}").into_bytes(), noise(i, 990)].concat();
        Op::Put(key, val(i, 0))
    }));
    s.write(&ops);
    s.flush();
    s.db.compact_all().expect("writer: compact_all");
    s.write(&puts((0..300).step_by(7), 1));
    s.write(&dels((3..300).step_by(31)));
    s.flush();
    s.db.compact().expect("writer: compact");
    s.write(&puts((0..300).step_by(11), 2));
    // The flush keeps the versions this snapshot reads.
    let snap = s.db.snapshot();
    s.write(&puts((0..300).step_by(22), 3));
    s.write(&dels((5..300).step_by(41)));
    s.flush();
    drop(snap);
    s.write(&puts([1, 2, 300], 4));
    s.write(&dels([4]));
    let (fs, _, want) = s.close();
    (fs, want)
}

/// A dictionary needs over 4 MiB of values in one table (its training
/// prefix) and more after it to score it on: long texts of a few shared
/// paragraphs, so that the table is small.
fn write_default() -> (SimFs, Expected) {
    let mut o = Options::default();
    o.reserve_bytes = Some(4_096);
    let mut s = Script::new(2, o);
    let mut ops = edges();
    ops.extend((0..200).map(|i| {
        let key = format!("b-inline{i:03}").into_bytes();
        Op::Put(key, noise(0xB000 + i, 40))
    }));
    let paragraphs: Vec<Vec<u8>> = (0..40).map(|i| noise(0xC000 + i, 1_024)).collect();
    let mut r = SimRng::new(0xF31B);
    let mut raw = 0;
    for i in 0.. {
        if raw > (4 << 20) + (100 << 10) {
            break;
        }
        // One in five starts with 1,500 bytes that do not pack, so it is
        // too long for a key page packed; one in eleven does not pack.
        let mut v = noise(0xD000 + i, if i % 5 == 2 { 1_500 } else { 40 });
        if i % 11 == 5 {
            v = noise(0xD000 + i, 2_000);
        } else {
            let first = r.below(40) as usize;
            for j in 0..8 + r.below(12) as usize {
                v.extend_from_slice(&paragraphs[(first + 7 * j) % 40]);
            }
        }
        raw += v.len();
        ops.push(Op::Put(k(i), v));
    }
    // Only separate values, under keys so long that they fill two key pages
    // and more, so that one page at least holds no value itself. They sort
    // after the training prefix: a value in it may end up in the dictionary,
    // and then packs into its key page, incompressible or not.
    ops.extend((0..30).map(|i| {
        let key = [format!("z-separate{i:02}").into_bytes(), noise(i, 300)].concat();
        Op::Put(key, noise(0xA000 + i, 1_100 + 10 * i as usize))
    }));
    s.write(&ops);
    s.flush();
    s.db.compact_all().expect("writer: compact_all");
    s.write(&puts((0..200).step_by(13), 1));
    // Packed without a dictionary.
    let packs = |i: u64| Op::Put(k(i), noise(0xE000 + i, 300).repeat(5));
    s.write(&[packs(20), packs(21), packs(22)]);
    s.write(&dels([30, 31, 32]));
    s.flush();
    s.db.compact().expect("writer: compact");
    s.write(&puts((0..200).step_by(19), 2));
    s.write(&dels([40, 41]));
    s.flush();
    s.write(&puts([50, 51], 3));
    s.write(&dels([60]));
    let (fs, _, want) = s.close();
    (fs, want)
}

fn write_range_deletes() -> (SimFs, Expected) {
    let mut s = Script::new(3, no_reserve(Options::default()));
    let range = |a, b| Op::Range(k(a), Some(k(b)));
    let mut ops = edges();
    ops.extend(puts(0..400, 0));
    s.write(&ops);
    s.flush();
    s.db.compact_all().expect("writer: compact_all");
    s.write(&puts((0..200).step_by(10), 1));
    s.write(&[range(50, 60)]);
    s.flush();
    s.db.compact().expect("writer: compact");
    // Over older data in the levels below; the last one, without an end,
    // over the greatest key.
    s.write(&[range(100, 120), Op::Range(b"z".to_vec(), None)]);
    s.write(&puts([105], 2));
    s.flush();
    s.write(&[range(200, 203)]);
    s.flush();
    s.write(&[range(300, 310)]);
    s.write(&puts([305], 4));
    s.write(&[Op::Put(b"zz".to_vec(), b"after the range delete".to_vec())]);
    let (fs, _, want) = s.close();
    (fs, want)
}

fn write_large() -> (SimFs, Expected) {
    let mut s = Script::new(4, no_reserve(Options::default()));
    let mut ops = edges();
    ops.extend(puts(0..20, 1));
    for len in [1_100, 5_000, 65_536, 65_537, 140_000] {
        let key = format!("large{len:06}").into_bytes();
        ops.push(Op::Put(key, noise(len, len as usize)));
    }
    s.write(&ops);
    s.flush();
    s.db.compact_all().expect("writer: compact_all");
    s.write(&puts([3, 4], 2));
    let (fs, _, want) = s.close();
    (fs, want)
}

fn write_log_only() -> (SimFs, Expected) {
    let mut s = Script::new(5, no_reserve(Options::default()));
    s.write(&edges());
    s.write(&puts(0..12, 1));
    s.write(&[Op::Range(k(4), Some(k(6)))]);
    s.write(&dels([7]));
    s.db.close().expect("writer: close");
    s.db = open(&s.fs, s.opts.clone()).expect("writer: reopen");
    s.write(&puts([4], 2));
    s.write(&[Op::Range(b"z".to_vec(), None)]);
    s.write(&puts(20..24, 2));
    // A write a crash cuts: the model never has it.
    let torn = Op::Put(b"torn".to_vec(), noise(5, 600));
    s.db.write(&batch(&[torn]), false).expect("writer: write");
    s.want.insert(b"torn".to_vec(), None);
    let (fs, _, want) = s.close();
    let (name, b) = live_segments(&arc(&fs), dir()).pop().expect("a segment");
    let last = *wal_records(&b).last().expect("a record");
    let cut = (last.0 + last.1) / 2;
    rewrite(&fs, &dir().join("wal").join(name), &b[..cut]);
    (fs, want)
}

fn write_repaired() -> (SimFs, Expected) {
    let mut s = Script::new(6, no_reserve(Options::default()));
    let mut ops = edges();
    ops.extend(puts(0..120, 0));
    s.write(&ops);
    s.flush();
    s.db.compact_all().expect("writer: compact_all");
    s.write(&puts((0..120).step_by(9), 1));
    s.write(&dels([10, 11]));
    s.flush();
    s.write(&puts([12, 13], 2));
    s.write(&dels([14]));
    s.write(&[Op::Range(k(30), Some(k(35)))]);
    let (fs, o, want) = s.close();
    for n in fs.list(dir()).expect("list") {
        if n == "CURRENT" || n.starts_with("MANIFEST-") {
            fs.remove(&dir().join(n)).expect("remove");
        }
    }
    fs.sync_dir(dir()).expect("sync_dir");
    let r = repair(arc(&fs), dir(), &RepairOptions::new(o)).expect("writer: repair");
    assert!(
        r.manifest_rebuilt && !r.lost() && r.wal.records_merged == 3,
        "writer: {}",
        r.to_json()
    );
    (fs, want)
}

/// Writes one store.
type Write = fn() -> (SimFs, Expected);

/// Prints what the store holds.
fn describe(name: &str, fs: &SimFs, all: &BTreeMap<PathBuf, Vec<u8>>, want: &Expected) {
    let bytes: usize = all.values().map(Vec::len).sum();
    println!(
        "{name}: {bytes} B in {} files, {} keys",
        all.len(),
        want.len()
    );
    for (p, b) in all {
        println!("  {} {}", p.display(), b.len());
    }
    let ts = sim_tables(fs);
    println!("  {}", ce_util::describe(&ts));
    println!("  {}", repair_util::shape(&ts));
    for t in &ts {
        let mut n: BTreeMap<String, usize> = BTreeMap::new();
        for x in kinds(fs, t) {
            *n.entry(format!("{x:?}")).or_default() += 1;
        }
        println!("  {} {n:?} dicts {:?}", t.name, t.footer.codec.dicts);
    }
}

/// The writer of the committed files, kept as the record of how they were
/// made. Run by hand, once, with `GLUON_BLESS=1`; it refuses to touch an
/// existing directory, and puts the files' hash into [`FROZEN_1_0`]. A
/// store is written only after it was made twice with the same bytes and
/// passed the checks of every test above, each of which runs whether or not
/// another failed.
#[test]
#[ignore = "writes tests/golden_stores/1.0, once"]
fn write_the_golden_stores() {
    assert!(bless_util::blessing(), "GLUON_BLESS=1 writes the stores");
    assert!(
        !root().exists(),
        "{} exists: golden stores are never written again",
        root().display()
    );
    let writers: [Write; 6] = [
        write_runs,
        write_default,
        write_range_deletes,
        write_large,
        write_log_only,
        write_repaired,
    ];
    let mut failed: Vec<String> = Vec::new();
    let mut run = |what: String, f: &dyn Fn()| {
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err() {
            failed.push(what);
        }
    };
    let mut stores = BTreeMap::new();
    for (name, w) in NAMES.into_iter().zip(writers) {
        let (fs, want) = w();
        let all = tree(&fs, dir());
        run(format!("{name}: contents"), &|| {
            describe(name, &fs, &all, &want)
        });
        run(format!("{name}: reproducible"), &|| {
            assert_eq!(tree_diff(&all, &tree(&w().0, dir())), None);
            assert_eq!(decode_expected(&encode_expected(&want)), want);
        });
        run(format!("{name}: purpose"), &|| check_purpose(name, &fs));
        run(format!("{name}: reads"), &|| check_reads(name, &fs, &want));
        run(format!("{name}: lives on"), &|| {
            check_lives_on(name, &fs, &want)
        });
        stores.insert(name, (fs, want));
    }
    run("newer stores".to_owned(), &|| check_newer(&stores));
    assert!(failed.is_empty(), "nothing written: {failed:?} failed");
    let mut out: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (name, (fs, want)) in &stores {
        for (p, b) in tree(fs, dir()) {
            let p = p.strip_prefix(dir()).unwrap().to_str().unwrap().to_owned();
            out.insert(format!("{name}/{p}"), b);
        }
        let e = encode_expected(want).into_bytes();
        out.insert(format!("{name}.expected"), e);
    }
    for (name, b) in &out {
        let p = root().join(name);
        std::fs::create_dir_all(p.parent().unwrap()).expect("create_dir_all");
        std::fs::write(&p, b).expect("write");
    }
    let h = frozen_hash(&out);
    bless_util::digest("golden_stores.rs", "FROZEN_1_0", FROZEN_1_0, h);
}
