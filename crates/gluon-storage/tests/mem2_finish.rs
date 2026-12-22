//! Slice MEM-2, part A: how a compaction's `finish` copies the large values
//! it left in its inputs, beyond what `mem2_compaction.rs` checks.
//!
//! - `finish_copies_in_pieces`: no read of an input and no append to an
//!   output is over 1 MiB, and values up to 64 MiB come out whole;
//! - `an_io_error_in_finish_blames_no_input`: a failed append to the output,
//!   or a failed read of an input, while `finish` copies: the store is
//!   poisoned, as for any other I/O error of a job, and no table is
//!   isolated;
//! - `damage_behind_the_dictionary_prefix`: a damaged large value whose
//!   reference went through the dictionary prefix buffer: the input is
//!   named and isolated, and the next compaction is refused for it without
//!   poisoning the store.

mod audit_util;
mod bg_util;
mod isolate_util;
mod mem2_util;
mod verify_util;

use std::io;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bg_util::{Ev, HookFs, is_table};
use gluon_storage::compress::{Codec, CompressionOptions};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, Error, Options, WriteBatch};
use isolate_util::{
    assert_no_stray_tables, assert_writable, bad_numbers, is_corruption, names_table,
};
use mem2_util::*;
use verify_util::{PAGE, in_page, rot_in, sim_tables};

fn inline() -> Options {
    let mut o = opts();
    o.background = Background::Inline;
    o.l0_compaction_trigger = 16;
    o.l0_stop_trigger = 16;
    o
}

fn open_dyn(fs: &Arc<HookFs>, o: Options) -> Db {
    let fs: Arc<dyn Fs> = fs.clone();
    Db::open(fs, verify_util::dir(), o).unwrap_or_else(|e| panic!("open: {e}"))
}

/// Two L0 tables: large values of `lens`, each written twice.
fn two_tables(db: &Db, lens: &[usize]) -> Model {
    let mut m = Model::new();
    for round in 0..2u64 {
        for (i, &len) in (0..).zip(lens) {
            let tag = i | round << 32;
            db.put(&key(i), &noise(tag, len)).expect("put");
            m.insert(i, (tag, len));
        }
        db.flush().expect("flush");
    }
    m
}

#[test]
fn finish_copies_in_pieces() {
    let sim = SimFs::new();
    let fs = HookFs::over(&sim);
    let db = open_dyn(&fs, inline());
    let m = two_tables(&db, &[100_000, 5 << 20, 64 << 20, SEGMENT + 1]);
    let (read, appended) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicU64::new(0)));
    let (r, a) = (Arc::clone(&read), Arc::clone(&appended));
    fs.set_hook(move |ev| {
        match ev {
            Ev::Append { path, len } if is_build(path) => {
                a.fetch_max(*len as u64, Ordering::SeqCst);
            }
            Ev::Read { path, len, .. } if is_table(path) => {
                r.fetch_max(*len as u64, Ordering::SeqCst);
            }
            _ => {}
        }
        Ok(())
    });
    db.compact().expect("compact");
    fs.clear_hook();
    // A piece is 1 MiB: the longest of a value of 2 MiB or more is that.
    assert_eq!(read.load(Ordering::SeqCst), MIB, "the longest read");
    assert_eq!(appended.load(Ordering::SeqCst), MIB, "the longest append");
    check_gets(&db, &m, "compacted");
    let r = db.verify().expect("verify");
    assert!(r.is_clean(), "{:?}", r.problems);
    db.close().expect("close");
}

#[test]
fn an_io_error_in_finish_blames_no_input() {
    for fail_read in [false, true] {
        let ctx = if fail_read { "input read" } else { "append" };
        let sim = SimFs::new();
        let fs = HookFs::over(&sim);
        let db = open_dyn(&fs, inline());
        let m = two_tables(&db, &[3 << 20, 3 << 20]);
        let (copying, fired) = (AtomicBool::new(false), Arc::new(AtomicBool::new(false)));
        let f = Arc::clone(&fired);
        fs.set_hook(move |ev| {
            let fail = match ev {
                // With only large values the first append of a whole piece
                // is `finish`'s.
                Ev::Append { path, len } if is_build(path) && *len as u64 >= MIB / 2 => {
                    copying.swap(true, Ordering::SeqCst) && !fail_read
                }
                Ev::Read { path, .. } if is_table(path) && !is_build(path) => {
                    copying.load(Ordering::SeqCst) && fail_read
                }
                _ => false,
            };
            if fail {
                f.store(true, Ordering::SeqCst);
                return Err(io::Error::other("injected"));
            }
            Ok(())
        });
        let e = db.compact().expect_err(ctx);
        fs.clear_hook();
        assert!(fired.load(Ordering::SeqCst), "{ctx}: test bug: no fault");
        assert!(!is_corruption(&e), "{ctx}: got {e:?}");
        assert_eq!(bad_numbers(&db), Vec::<u64>::new(), "{ctx}: isolated");
        let w = db.put(&key(99), b"v");
        assert!(matches!(w, Err(Error::Poisoned)), "{ctx}: write: {w:?}");
        drop(db);
        let db = open_dyn(&fs, inline());
        check_gets(&db, &m, ctx);
        assert_eq!(
            build_files(&sim, verify_util::dir()),
            Vec::<String>::new(),
            "{ctx}: left after the reopen"
        );
        db.close().expect("close");
    }
}

#[test]
fn damage_behind_the_dictionary_prefix() {
    let ctx = "dictionary prefix";
    let mut o = inline();
    o.compression = CompressionOptions::default();
    o.compression.codec = Codec::Simdlz;
    o.memtable_bytes = 32 << 20;
    o.table_bytes = 64 << 20;
    let sim = SimFs::new();
    let fs = HookFs::over(&sim);
    let db = open_dyn(&fs, o.clone());
    // 6 MB of text around one large value, so the prefix buffer fills after
    // it; the second table rewrites other keys.
    const LARGE: u64 = 100;
    let text = |i: u64, round: u64| {
        let rec = format!("{{\"table\":\"segment-{}\",\"round\":{round}}},", i % 97);
        rec.repeat(2_000 / rec.len()).into_bytes()
    };
    for round in 0..2u64 {
        let mut b = WriteBatch::new();
        for i in (0..3_000u64).filter(|i| round == 0 || i % 3 == 0) {
            match i {
                LARGE => b.put(&key(i), &noise(i, 200_000)),
                _ => b.put(&key(i), &text(i, round)),
            };
        }
        db.write(&b, true).expect("write");
        db.flush().expect("flush");
    }
    db.close().expect("close");

    let ts = sim_tables(&sim);
    let t = ts
        .iter()
        .find(|t| t.footer.large_pages > 0)
        .expect("test bug: no large value");
    rot_in(&sim, &t.path, in_page(t.footer.large_first + 20, 0, PAGE));
    let db = open_dyn(&fs, o);
    let e = db.compact().expect_err("a compaction over a damaged value");
    assert!(
        is_corruption(&e) && names_table(&e.to_string(), t.meta.number),
        "{ctx}: {e:?}"
    );
    assert_eq!(bad_numbers(&db), vec![t.meta.number], "{ctx}");
    assert_no_stray_tables(&sim, ctx);
    // Again: refused before any output.
    let e = db
        .compact()
        .expect_err("a compaction over an isolated table");
    assert!(is_corruption(&e), "{ctx}: again: {e:?}");
    assert_eq!(
        build_files(&sim, verify_util::dir()),
        Vec::<String>::new(),
        "{ctx}"
    );
    assert_writable(&db, b"mem2/after", ctx);
    for i in (0..3_000).filter(|&i| i != LARGE) {
        let want = text(i, u64::from(i % 3 == 0));
        let got = db.get(&key(i)).unwrap_or_else(|e| panic!("{ctx}: {e}"));
        assert!(got.as_deref() == Some(&want[..]), "{ctx}: key {i}");
    }
    db.close().expect("close");
}
