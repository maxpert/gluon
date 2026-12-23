//! A store written by a build before the format was settled is refused, and
//! left byte for byte as it was. There is no migration.
//!
//! `tests/golden_stores/refused/default/` is such a store, from a real run:
//! manifest version 1, table footers of version 2, codec byte 1 on the key
//! pages that hold compressed values. It is an input only: it is never
//! written again.
//!
//! - `the_old_store_is_refused_and_untouched`: every open and every repair,
//!   with all of its files, without `CURRENT`, and without a manifest. An
//!   open that finds no version to read (it stops at the missing `CURRENT`
//!   or manifest) still fails and still changes nothing.
//! - `an_old_table_in_a_new_store_is_refused_and_not_isolated`: its largest
//!   table under a new store's identity, listed there: first as it is (footer
//!   version 2), then with a footer of version 3, which leaves codec byte 1
//!   on its key pages.
//!
//! The same three fields one by one, on tables and manifests of this build:
//! `unsupported_version.rs`.

mod audit_util;
mod verify_util;

use std::path::{Path, PathBuf};

use audit_util::{tree, tree_diff};
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Error, Options, Result};
use verify_util::{arc, dir, install_manifest, open, opts, reseal, rewrite, ro_opts, state};

/// XXH3-64 over every file of the old store, by name ([`load`]).
const OLD_STORE_XXH3: u64 = 0x6469_329e_0dd7_7d06;

// ───────────────────────────── the old store ─────────────────────────────

/// The old store's files: (path under the store directory, bytes), by path.
fn old_files() -> Vec<(PathBuf, Vec<u8>)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden_stores/refused/default");
    let mut out = Vec::new();
    let mut stack = vec![root.clone()];
    while let Some(d) = stack.pop() {
        for f in std::fs::read_dir(&d).unwrap_or_else(|e| panic!("{}: {e}", d.display())) {
            let p = f.expect("a directory entry").path();
            if p.is_dir() {
                stack.push(p);
            } else if !p.file_name().unwrap().to_string_lossy().starts_with('.') {
                let b = std::fs::read(&p).expect("read");
                out.push((p.strip_prefix(&root).unwrap().to_path_buf(), b));
            }
        }
    }
    out.sort();
    out
}

/// The old store on a `SimFs`, every byte durable.
fn load() -> SimFs {
    let files = old_files();
    let mut all = Vec::new();
    for (p, b) in &files {
        all.extend_from_slice(p.to_str().expect("a UTF-8 name").as_bytes());
        all.push(0);
        all.extend_from_slice(&(b.len() as u64).to_le_bytes());
        all.extend_from_slice(b);
    }
    let h = xxhash_rust::xxh3::xxh3_64_with_seed(&all, 0);
    assert_eq!(
        h, OLD_STORE_XXH3,
        "a file of the old store changed, came or went: restore it ({h:#018x})"
    );
    let fs = SimFs::new();
    for (p, b) in files {
        let p = dir().join(p);
        let parent = p.parent().unwrap().to_path_buf();
        fs.create_dir_all(&parent).expect("create_dir_all");
        let mut f = fs.create(&p).expect("create");
        f.append(&b).expect("append");
        f.sync().expect("sync");
        drop(f);
        fs.sync_dir(&parent).expect("sync_dir");
    }
    fs
}

/// The old store without the files `gone` names.
fn without(gone: impl Fn(&str) -> bool) -> SimFs {
    let fs = load();
    let mut n = 0;
    for name in fs.list(dir()).expect("list") {
        if gone(&name) {
            fs.remove(&dir().join(name)).expect("remove");
            n += 1;
        }
    }
    assert!(n > 0, "fixture: no file removed");
    fs.sync_dir(dir()).expect("sync_dir");
    fs
}

// ───────────────────────────── the refusal ─────────────────────────────

/// Why `e` is not the refusal of an older version: `found` below the
/// `supported` this build writes, a file named, and a text that says so.
fn wrong_refusal(e: &Error, want: &[(u64, u64)]) -> Option<String> {
    let Error::UnsupportedVersion {
        path,
        found,
        supported,
        ..
    } = e
    else {
        return Some(format!("got {e:?}"));
    };
    if !want.contains(&(*found, *supported)) || !path.starts_with(dir()) {
        return Some(format!("want one of {want:?} (found, supported): {e:?}"));
    }
    let text = e.to_string();
    let says = [
        format!("{found:#x}"),
        format!("{supported:#x}"),
        "older".to_owned(),
        "no migration".to_owned(),
        "the store is unchanged".to_owned(),
    ];
    let missing: Vec<_> = says.iter().filter(|s| !text.contains(*s)).collect();
    (!missing.is_empty() || text.contains("newer"))
        .then(|| format!("the text misses {missing:?} or says \"newer\": {text}"))
}

/// Runs `f` on a fork of `fs`. It must fail; `judge` says what is wrong with
/// the error. Every file must stay as it was.
fn refused<T>(
    fs: &SimFs,
    how: &str,
    f: impl FnOnce(&SimFs) -> Result<T>,
    judge: impl FnOnce(&Error) -> Option<String>,
) -> Vec<String> {
    let fs = fs.fork();
    let before = tree(&fs, dir());
    let why = match f(&fs) {
        Ok(_) => Some("accepted".to_owned()),
        Err(e) => judge(&e),
    };
    why.into_iter()
        .chain(tree_diff(&before, &tree(&fs, dir())))
        .map(|w| format!("{how}: {w}"))
        .collect()
}

fn repairs(fs: &SimFs, what: &str, want: &[(u64, u64)]) -> Vec<String> {
    let mut bad = Vec::new();
    for rebuild in [false, true] {
        let mut o = RepairOptions::new(opts());
        o.rebuild_manifest = rebuild;
        bad.extend(refused(
            fs,
            &format!("{what}: repair, rebuild_manifest {rebuild}"),
            |fs| repair(arc(fs), dir(), &o),
            |e| wrong_refusal(e, want),
        ));
    }
    bad
}

#[track_caller]
fn report(bad: &[String]) {
    assert!(
        bad.is_empty(),
        "{} failures:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

const MANIFEST: (u64, u64) = (1, 2);
const FOOTER: (u64, u64) = (2, 3);

#[test]
fn the_old_store_is_refused_and_untouched() {
    let modes = || {
        let mut defaults = Options::default();
        defaults.reserve_bytes = Some(0);
        [
            ("open", opts()),
            ("open with the defaults", defaults),
            ("read-only open", ro_opts()),
        ]
    };
    let mut bad = Vec::new();

    let fs = load();
    for (how, o) in modes() {
        bad.extend(refused(
            &fs,
            how,
            |fs| open(fs, o),
            |e| wrong_refusal(e, &[MANIFEST]),
        ));
    }
    bad.extend(repairs(&fs, "whole", &[MANIFEST]));

    let no_manifest = without(|n| n.starts_with("MANIFEST-"));
    for (what, fs, want) in [
        (
            "no CURRENT",
            without(|n| n == "CURRENT"),
            &[MANIFEST, FOOTER][..],
        ),
        ("no manifest", no_manifest, &[FOOTER]),
    ] {
        for (how, o) in modes() {
            bad.extend(refused(
                &fs,
                &format!("{what}: {how}"),
                |fs| open(fs, o),
                |e| match e {
                    Error::Corruption(_) => None,
                    e => wrong_refusal(e, want),
                },
            ));
        }
        bad.extend(repairs(&fs, what, want));
    }
    report(&bad);
}

// ───────────────────────────── an old table ─────────────────────────────

const PAGE: usize = 4096;

fn u16_at(b: &[u8], at: usize) -> usize {
    u16::from_le_bytes(b[at..at + 2].try_into().unwrap()).into()
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// The identity in a footer's own bytes.
fn footer_identity(b: &[u8]) -> gluon_storage::page::ObjectIdentity {
    gluon_storage::page::ObjectIdentity {
        store_uuid: b[0x20..0x30].try_into().unwrap(),
        origin_shard: u32::from_le_bytes(b[0x30..0x34].try_into().unwrap()),
        object_id: u64_at(b, 0x10),
        nonce: u64_at(b, 0x18),
    }
}

/// A new store whose one table is the old store's largest, every sealed page
/// of it resealed under the new table's identity; `edit` changes its footer.
/// Returns the store and the table's path.
fn store_with_old_table(edit: impl FnOnce(&mut [u8])) -> (SimFs, PathBuf) {
    let fs = SimFs::new();
    let db = open(&fs, opts()).expect("open");
    // More writes than the old table's largest sequence number.
    for i in 0..1_000u32 {
        db.put(&i.to_be_bytes(), b"a value").expect("put");
    }
    db.flush().expect("flush");
    db.compact_all().expect("compact_all");
    db.close().expect("close");

    let (_, mut b) = old_files()
        .into_iter()
        .filter(|(p, _)| p.extension().is_some_and(|x| x == "gtb"))
        .max_by_key(|(_, b)| b.len())
        .expect("fixture: a table");
    let at = b.len() - PAGE;
    let old = footer_identity(&b[at..]);

    let a = arc(&fs);
    let mut st = state(&a, dir());
    let m = st
        .levels
        .iter_mut()
        .flatten()
        .next()
        .expect("fixture: the new table");
    let new = verify_util::identity(m);
    let f = &mut b[at..];
    f[0x10..0x18].copy_from_slice(&new.object_id.to_le_bytes());
    f[0x18..0x20].copy_from_slice(&new.nonce.to_le_bytes());
    f[0x20..0x30].copy_from_slice(&new.store_uuid);
    f[0x30..0x34].copy_from_slice(&new.origin_shard.to_le_bytes());
    // Resealed under the old seed, so that the loop below takes the footer
    // for a sealed page like the others.
    reseal(f, old.seed());
    let mut codec_1 = 0;
    for p in b.chunks_mut(PAGE) {
        let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&p[..0xFF8], old.seed());
        if sum == u64_at(p, 0xFF8) && u64_at(p, 0xFE8) == old.object_id {
            codec_1 += usize::from(p[0xFF4] == 1 && p[0xFF5] == 1);
            p[0xFE8..0xFF0].copy_from_slice(&new.object_id.to_le_bytes());
            reseal(p, new.seed());
        }
    }
    assert!(codec_1 > 0, "fixture: no key page with codec byte 1");
    let f = &mut b[at..];
    edit(f);
    reseal(f, new.seed());

    m.size = (at + PAGE) as u64;
    m.smallest = f[0x100..0x100 + u16_at(f, 0xA8)].to_vec();
    m.largest = f[0x500..0x500 + u16_at(f, 0xAA)].to_vec();
    m.entries = u64_at(f, 0x70);
    (m.min_seq, m.max_seq) = (u64_at(f, 0x88), u64_at(f, 0x90));
    let path = dir().join(verify_util::table_name(m.number));
    assert!(
        m.max_seq <= st.last_seq,
        "fixture: the old sequence numbers"
    );
    install_manifest(&a, dir(), st);
    rewrite(&fs, &path, &b);
    (fs, path)
}

#[test]
fn an_old_table_in_a_new_store_is_refused_and_not_isolated() {
    let mut bad = Vec::new();

    // As it is: the open reads the footer.
    let (fs, path) = store_with_old_table(|f| assert_eq!(f[0x08], 2, "fixture: the version"));
    let judge = |e: &Error| {
        let named = matches!(e, Error::UnsupportedVersion { path: p, .. } if *p == path);
        wrong_refusal(e, &[FOOTER]).or_else(|| (!named).then(|| format!("another file: {e}")))
    };
    for (how, o) in [("open", opts()), ("read-only open", ro_opts())] {
        bad.extend(refused(&fs, how, |fs| open(fs, o), judge));
    }
    bad.extend(repairs(&fs, "footer version 2", &[FOOTER]));

    // Under a footer of version 3 that names codec 4 the open succeeds; the
    // first read of a key page with codec byte 1 does not. The table is not
    // damaged, so nothing isolates it.
    let (fs, path) = store_with_old_table(|f| {
        f[0x08] = 3;
        assert_eq!(f[0xF1], 1 << 1, "fixture: codec_mask");
        f[0xF1] = 1 << 4;
    });
    let judge = |e: &Error| match e {
        Error::UnsupportedVersion { path: p, found, .. } if *p == path && *found == 1 => None,
        e => Some(format!("{e:?}")),
    };
    bad.extend(refused(
        &fs,
        "codec byte 1: scan",
        |fs| open(fs, ro_opts())?.scan(b"", None, usize::MAX),
        judge,
    ));
    bad.extend(
        match open(&fs.fork(), opts()) {
            Ok(db) => {
                let e = db.compact_all().expect_err("compact_all accepts codec 1");
                let isolated = !db.bad_tables().is_empty();
                judge(&e)
                    .into_iter()
                    .chain(isolated.then(|| "isolated as bad".to_owned()))
                    .collect::<Vec<_>>()
            }
            Err(e) => vec![format!("open: {e:?}")],
        }
        .into_iter()
        .map(|w| format!("codec byte 1: compact_all: {w}")),
    );
    for rebuild in [false, true] {
        let mut o = RepairOptions::new(opts());
        o.rebuild_manifest = rebuild;
        bad.extend(refused(
            &fs,
            &format!("codec byte 1: repair, rebuild_manifest {rebuild}"),
            |fs| repair(arc(fs), dir(), &o),
            judge,
        ));
    }
    report(&bad);
}
