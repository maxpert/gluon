//! Hostile range-tombstone input: damaged footers, section pages, streams and
//! manifest records.
//!
//! Each case is a checksum-valid table or manifest made by
//! `rdel_fmt_util` (the reference encoder, mutated and resealed under the
//! object's seed). Each must be `Corruption`, never a panic and never a
//! wrong answer.
//!
//! **Get before scan**, so that a scan cannot find the damage first and hide
//! what a point read does with it: every table case is read through
//! `Table2::open`, the table-level `get`/`get_value` and `Table2Iter`
//! (`assert_hostile` of `g3a_util`: point reads first, on their own); then
//! through the engine, with the table at L1, in the Full and the shell form:
//! point reads first, then a forward and a reverse scan. Every answer is
//! `Corruption` or the model's, and at least one is `Corruption`. The one
//! exception is a footer flag no version has used (bit 31): a newer build's
//! table, so `UnsupportedVersion` naming the file takes `Corruption`'s place
//! on every path ([`newer`]).
//!
//! Manifest cases are read by `Db::open` (the record's own rules, at any
//! level). A record that disagrees with its table fails at `Db::open` when the
//! table is in L0, or at the first read that loads it when it is deeper.
//!
//! Each test first checks its valid control: the same fixture, unmutated,
//! opens and reads back.
//!
//! The batch cases are in `src/batch/rdel_tests.rs` and `wal_v2.rs`
//! (`malformed_or_oversized_op3_is_refused_and_a_bad_record`).

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_fmt_util;
mod rdel_util;

use gluon_storage::IterOptions;
use gluon_storage::fs::SimFs;
use gluon_storage::manifest::{Identity, TableMeta};
use gluon_storage::table2::FooterRd;

use g3a_util::*;
use rdel_fmt_util::named::{self, m50, o};
use rdel_fmt_util::section::*;
use rdel_fmt_util::store::{self, Placed, Wal};
use rdel_fmt_util::{fr, show};
use rdel_util::oracle::Frag;

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// 30 bounded fragments of 151-byte keys below `m` (two sequences each)
/// and an unbounded last one above `m049`: a stream of 9,711 bytes, three
/// section pages. No fragment holds a key of [`m50`].
fn frags3() -> Vec<Frag> {
    let mut v: Vec<Frag> = (0..30u64)
        .map(|i| {
            let mut s = format!("a{i:03}").into_bytes();
            s.resize(151, b'x');
            let mut e = s.clone();
            e[150] = b'y';
            fr(&s, Some(&e), &[5001 + 2 * i, 5000 + 2 * i])
        })
        .collect();
    v.push(fr(b"zz", None, &[6000, 10]));
    v
}

/// The fixtures of one test: the store's base and identity.
struct Env {
    base: SimFs,
    ident: Identity,
}

impl Env {
    fn new() -> Env {
        let (base, ident) = store::base_store();
        Env { base, ident }
    }

    fn id(&self) -> ObjectIdentity {
        store::table_id(&self.ident, 100)
    }

    /// The flagged table with entries ([`m50`], [`frags3`]).
    fn t(&self) -> RdTable {
        let t = rd_table(&m50(), &o(), self.id(), &frags3());
        assert_eq!(t.rd.len(), 3, "fixture: three section pages");
        t
    }

    /// The entry-free table ([`frags3`]).
    fn e(&self) -> RdTable {
        rd_table(&Model::default(), &o(), self.id(), &frags3())
    }

    /// The unflagged table ([`m50`]).
    fn plain(&self) -> RdTable {
        rd_table(&m50(), &o(), self.id(), &[])
    }

    /// `t` with the footer's `rd` fields changed by `f`, re-encoded.
    fn rd_fields(&self, t: &RdTable, f: impl FnOnce(&mut FooterRd)) -> RdTable {
        let mut t = t.clone();
        f(t.footer.rd.as_mut().expect("a flagged fixture"));
        t.reencode_footer();
        t
    }

    /// A table of `model` whose section holds `stream` and whose footer
    /// says `rd`.
    fn raw(&self, model: &Model, frags: &[Frag], stream: &[u8], rd: FooterRd) -> RdTable {
        rd_table_raw(model, &o(), self.id(), frags, stream, Some(rd))
    }

    /// A table of `model` and the (possibly non-canonical) `frags`, with
    /// totals that match them.
    fn listed(&self, model: &Model, frags: &[Frag]) -> RdTable {
        let s = stream(frags);
        let rd = footer_rd(frags, pages_for(s.len()));
        self.raw(model, frags, &s, rd)
    }
}

/// The record the manifest holds for the hostile table `t`, made from its
/// valid version `valid`: `valid`'s record with `t`'s size.
fn record_for(valid: &RdTable, t: &RdTable) -> TableMeta {
    let mut m = valid.meta();
    m.size = u64::from(t.n_pages()) * PAGE_SIZE as u64;
    m
}

/// The model's newest visible values (`None`: a tombstone), by key.
fn latest(model: &Model) -> Vec<(Vec<u8>, Option<Vec<u8>>)> {
    model
        .0
        .iter()
        .map(|(k, vs)| {
            let (kind, v) = vs.values().next().unwrap();
            (k.clone(), (*kind == Kind::Value).then(|| v.clone()))
        })
        .collect()
}

/// Keys that make the engine load a table of `frags` and `model`: the
/// model's keys, and for an entry-free table each fragment's start (whose
/// answer is `None` whether or not the fragment applies).
fn probe_keys(model: &Model, frags: &[Frag]) -> Vec<(Vec<u8>, Option<Vec<u8>>)> {
    let mut v = latest(model);
    if model.is_empty() {
        v.extend(frags.iter().take(4).map(|f| (f.start.clone(), None)));
    }
    v
}

/// The error a hostile table must give, on every path.
#[derive(Debug, Clone, Copy)]
enum Refusal {
    Corruption,
    /// `UnsupportedVersion` naming table 100's file.
    Newer,
}

impl Refusal {
    fn is(self, e: &Error) -> bool {
        match (self, e) {
            (Refusal::Corruption, Error::Corruption(_)) => true,
            (Refusal::Newer, Error::UnsupportedVersion { path, .. }) => {
                path.file_name() == store::table_path(100).file_name()
            }
            _ => false,
        }
    }
}

/// What one engine read gave: true the model's answer, false the error
/// `no`; a wrong answer or another error panics.
fn judge<T: PartialEq + std::fmt::Debug>(
    r: gluon_storage::Result<T>,
    want: &T,
    no: Refusal,
    what: &str,
) -> bool {
    match r {
        Ok(v) if &v == want => true,
        Ok(v) => panic!("{what}: a wrong answer: {v:?}, the model says {want:?}"),
        Err(e) if no.is(&e) => false,
        Err(e) => panic!("{what}: not {no:?}: {e:?}"),
    }
}

/// The engine half of a table case: `t` at L1 under the record `meta`,
/// Full and shell; point reads, then a forward and a reverse scan. Every
/// answer is the model's or `no`, and at least one is `no`.
fn engine_refuses(env: &Env, t: &RdTable, meta: &TableMeta, no: Refusal, what: &str) {
    let fs = env.base.fork();
    store::write_table(&fs, 100, &t.pages);
    let last = meta.max_seq.max(meta.rd.map_or(0, |r| r.max_seq)).max(1);
    let tag8 = meta.rd.is_some();
    let p = Placed {
        level: 1,
        meta: meta.clone(),
        tag8,
    };
    store::add_tables(&fs, &[p], &[], last, Wal::Empty(90));
    let probes = probe_keys(&t.model, &t.frags);
    let live: Vec<(Vec<u8>, Vec<u8>)> = probes
        .iter()
        .filter(|(_, v)| v.is_some())
        .map(|(k, v)| (k.clone(), v.clone().unwrap()))
        .collect();
    for (form, o) in [("Full", store::opts()), ("shell", store::shell_opts())] {
        let ctx = format!("{what} (engine, {form})");
        let r = no_panic(|| {
            let db = match store::open(&fs, o.clone()) {
                Ok(db) => db,
                Err(e) if no.is(&e) => return 1,
                Err(e) => panic!("{ctx}: open: not {no:?}: {e:?}"),
            };
            let mut refused = 0;
            for (k, v) in &probes {
                if !judge(db.get(k), v, no, &format!("{ctx}: get({})", show(k))) {
                    refused += 1;
                }
            }
            // A forward and a reverse scan, each stopping at the refusal.
            let mut it = match db.iter(IterOptions::default()) {
                Ok(it) => it,
                Err(e) if no.is(&e) => return refused + 1,
                Err(e) => panic!("{ctx}: iter: not {no:?}: {e:?}"),
            };
            let mut fwd = Vec::new();
            let mut step = it.seek_to_first();
            while step.is_ok() && it.valid() {
                fwd.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
                step = it.next();
            }
            match step {
                Ok(()) => assert!(fwd == live, "{ctx}: the forward scan is wrong"),
                Err(e) if no.is(&e) => {
                    assert!(live.starts_with(&fwd), "{ctx}: a wrong forward prefix");
                    refused += 1;
                }
                Err(e) => panic!("{ctx}: forward scan: not {no:?}: {e:?}"),
            }
            let mut rev = Vec::new();
            let mut step = it.seek_to_last();
            while step.is_ok() && it.valid() {
                rev.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
                step = it.prev();
            }
            match step {
                Ok(()) => {
                    rev.reverse();
                    assert!(rev == live, "{ctx}: the reverse scan is wrong");
                }
                Err(e) if no.is(&e) => {
                    rev.reverse();
                    assert!(live.ends_with(&rev), "{ctx}: a wrong reverse suffix");
                    refused += 1;
                }
                Err(e) => panic!("{ctx}: reverse scan: not {no:?}: {e:?}"),
            }
            refused
        })
        .unwrap_or_else(|p| panic!("{ctx}: panicked: {p}"));
        assert!(r > 0, "{ctx}: the hostile table was accepted");
    }
}

/// A table case: `Corruption` through the table API (g3a's
/// `assert_hostile`, every level) and through the engine.
fn hostile(env: &Env, valid: &RdTable, t: &RdTable, what: &str) {
    assert_hostile(&t.pages, t.n_pages(), t.id, &t.model, what);
    engine_refuses(env, t, &record_for(valid, t), Refusal::Corruption, what);
}

/// A footer flag no version has used: `UnsupportedVersion`, never
/// `Corruption`, through the table API (every level) and the engine.
fn newer(env: &Env, valid: &RdTable, t: &RdTable, what: &str) {
    for k in levels() {
        let r = no_panic(|| read_everything(&t.pages, t.n_pages(), t.id, k, &t.model))
            .unwrap_or_else(|p| panic!("{what}: level {}: panicked: {p}", k.level()));
        assert!(
            matches!(&r, Err(e) if Refusal::Newer.is(e)),
            "{what}: level {}: not {:?}: {r:?}",
            k.level(),
            Refusal::Newer
        );
    }
    engine_refuses(env, t, &record_for(valid, t), Refusal::Newer, what);
}

/// The control of a test: `valid` opens at every level, its list and
/// every entry read back, and the engine reads it (Full and shell).
fn control(env: &Env, valid: &RdTable) {
    for k in levels() {
        let tb = open_ok(&valid.pages, valid.id, k, "control");
        if !valid.frags.is_empty() {
            let got = tb.range_dels().expect("control: the list");
            rdel_util::assert_frags_eq("control", &rdel_util::frags_of(got), &valid.frags);
        }
        read_everything(&valid.pages, valid.n_pages(), valid.id, k, &valid.model)
            .unwrap_or_else(|e| panic!("control: level {}: {e}", k.level()));
    }
    let fs = env.base.fork();
    store::write_table(&fs, 100, &valid.pages);
    let meta = valid.meta();
    let last = meta.max_seq.max(meta.rd.map_or(0, |r| r.max_seq)).max(1);
    let tag8 = meta.rd.is_some();
    store::add_tables(
        &fs,
        &[Placed {
            level: 1,
            meta,
            tag8,
        }],
        &[],
        last,
        Wal::Empty(90),
    );
    for o in [store::opts(), store::shell_opts()] {
        let db = store::open(&fs, o).unwrap_or_else(|e| panic!("control: open: {e}"));
        for (k, v) in probe_keys(&valid.model, &valid.frags) {
            assert_eq!(
                db.get(&k).unwrap_or_else(|e| panic!("control: get: {e}")),
                v
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Footer
// ---------------------------------------------------------------------------

/// The footer's `rd_*` fields against its flag, the tiling of the regions, the
/// bounds on the totals (overflow included) and the sequence bounds, on the
/// table with entries and on the entry-free table. Flag bit 31, which no
/// version has used, is a newer build's.
#[test]
fn footer_rd_fields() {
    let env = Env::new();
    for valid in [env.t(), env.e()] {
        control(&env, &valid);
        let tag = if valid.model.is_empty() {
            "entry-free"
        } else {
            "entries"
        };
        let rd = valid.footer.rd.unwrap();
        let cap = u64::from(rd.pages) * USED_MAX as u64;
        let mut cases: Vec<(String, RdTable)> = Vec::new();
        let mut add = |w: &str, t: RdTable| cases.push((format!("{tag}: {w}"), t));
        add(
            "flag set, rd_pages 0",
            env.rd_fields(&valid, |r| r.pages = 0),
        );
        add(
            "flag set, rd_fragments 0",
            env.rd_fields(&valid, |r| r.fragments = 0),
        );
        add(
            "rd_seqs < rd_fragments",
            env.rd_fields(&valid, |r| r.seqs = r.fragments - 1),
        );
        add(
            "rd_pages one more than the section",
            env.rd_fields(&valid, |r| r.pages += 1),
        );
        add(
            "rd_pages one less than the section",
            env.rd_fields(&valid, |r| r.pages -= 1),
        );
        add(
            "rd_fragments above what its pages can hold",
            env.rd_fields(&valid, |r| r.fragments = (cap / 11 + 1) as u32),
        );
        add(
            "rd_seqs above what its pages can hold",
            env.rd_fields(&valid, |r| r.seqs = (cap / 8 + 1) as u32),
        );
        add(
            "rd_key_bytes above what its pages can hold",
            env.rd_fields(&valid, |r| r.key_bytes = cap + 1),
        );
        add(
            "the combined bound broken, each part within its own",
            env.rd_fields(&valid, |r| {
                let (f, s) = (u64::from(r.fragments), u64::from(r.seqs));
                r.key_bytes = cap - 8 * s - 3 * f + 1;
                assert!(
                    r.key_bytes <= cap && f * 11 <= cap && s * 8 <= cap,
                    "fixture"
                );
            }),
        );
        add(
            "rd_fragments 0xFFFF_FFFF and rd_seqs 0x2000_0000 (u32 products overflow)",
            env.rd_fields(&valid, |r| {
                r.fragments = 0xFFFF_FFFF;
                r.seqs = 0x2000_0000;
            }),
        );
        add("rd_min_seq 0", env.rd_fields(&valid, |r| r.min_seq = 0));
        add(
            "rd_max_seq above MAX_SEQ",
            env.rd_fields(&valid, |r| r.max_seq = MAX_SEQ + 1),
        );
        add(
            "rd_min_seq above rd_max_seq",
            env.rd_fields(&valid, |r| {
                r.min_seq = r.max_seq + 1;
            }),
        );
        for at in [F_RD_END, 0xF0, 0xFF] {
            let mut t = valid.clone();
            t.poke_footer(|b| b[at] = 1);
            add(
                &format!("flag set, byte {at:#x} of the reserved 0xE8..0x100"),
                t,
            );
        }
        let flagged = |bit: u32| {
            let mut t = valid.clone();
            t.poke_footer(|b| put32(b, F_FLAGS, 1 | (1 << bit)));
            t
        };
        add("flag bit 1 set", flagged(1));
        for (what, t) in cases {
            hostile(&env, &valid, &t, &what);
        }
        newer(
            &env,
            &valid,
            &flagged(31),
            &format!("{tag}: flag bit 31 set"),
        );
    }
}

/// A footer with the range-tombstone flag clear: each `rd_*` field non-zero in
/// turn, a byte of `0xE8..0x100`, flag bit 1 alone, `entries = 0`; and flag
/// bit 31, a newer build's.
#[test]
fn footer_flag_clear() {
    let env = Env::new();
    let valid = env.plain();
    control(&env, &valid);
    let mut cases: Vec<(String, RdTable)> = Vec::new();
    for (name, at, wide) in [
        ("rd_pages", F_RD_PAGES, false),
        ("rd_fragments", F_RD_FRAGMENTS, false),
        ("rd_seqs", F_RD_SEQS, false),
        ("rd_min_seq", F_RD_MIN_SEQ, true),
        ("rd_max_seq", F_RD_MAX_SEQ, true),
        ("rd_key_bytes", F_RD_KEY_BYTES, true),
    ] {
        let mut t = valid.clone();
        t.poke_footer(|b| {
            if wide {
                put64(b, at, 1);
            } else {
                put32(b, at, 1);
            }
        });
        cases.push((format!("flag clear, {name} 1"), t));
    }
    for at in [F_RD_END, 0xFF] {
        let mut t = valid.clone();
        t.poke_footer(|b| b[at] = 1);
        cases.push((format!("flag clear, byte {at:#x}"), t));
    }
    let flagged = |bit: u32| {
        let mut t = valid.clone();
        t.poke_footer(|b| put32(b, F_FLAGS, 1 << bit));
        t
    };
    cases.push(("flag clear, flag bit 1".into(), flagged(1)));
    let mut t = valid.clone();
    t.poke_footer(|b| put64(b, 0x70, 0));
    cases.push(("entries 0 without the flag".into(), t));
    for (what, t) in cases {
        hostile(&env, &valid, &t, &what);
    }
    newer(&env, &valid, &flagged(31), "flag clear, flag bit 31");
}

/// An entry-free table with each footer field that must then be zero non-zero
/// in turn, `filter_hash`, `filter_millibits_per_key` and `tcp_len` among
/// them.
#[test]
fn footer_entry_free_fields() {
    let env = Env::new();
    let valid = env.e();
    control(&env, &valid);
    let fields: [(&str, usize, u8); 22] = [
        ("key_pages", 0x34, 4),
        ("group_pages", 0x38, 4),
        ("large_pages", 0x40, 4),
        ("filter_pages_per_plane", 0x54, 4),
        ("filter_blocks", 0x58, 4),
        ("filter_millibits_per_key", 0x5C, 4),
        ("filter_planes", 0x60, 1),
        ("filter_hash", F_FILTER_HASH, 1),
        ("index_levels", 0x62, 1),
        ("index_pages", 0x68, 4),
        ("index_root", 0x6C, 4),
        ("distinct_keys", 0x78, 8),
        ("tombstones", 0x80, 8),
        ("min_seq", 0x88, 8),
        ("max_seq", 0x90, 8),
        ("raw_key_bytes", 0x98, 8),
        ("raw_value_bytes", 0xA0, 8),
        ("smallest_len", 0xA8, 2),
        ("largest_len", 0xAA, 2),
        ("tcp_len", 0xAC, 2),
        ("run_value_bytes", 0xB0, 8),
        ("large_value_bytes", 0xB8, 8),
    ];
    for (name, at, width) in fields {
        let mut t = valid.clone();
        t.poke_footer(|b| {
            b[at] = 1;
            assert!(width >= 1);
            if name == "smallest_len" {
                b[0x100] = b'a';
            }
            if name == "largest_len" {
                b[0x500] = b'z';
            }
        });
        hostile(&env, &valid, &t, &format!("entry-free, {name} 1"));
    }
}

/// An entry-free table's footer regions are pinned (`large_first =
/// filter_first = 0`, `index_first = rd_pages`, the section then the footer
/// tiling the object). Each of `large_first` (0x3C), `filter_first` (0x50) and
/// `index_first` (0x64) off its value, one at a time; `filter_first` past the
/// footer page among them (a reader that trusted it would compute `footer_no -
/// filter_first`).
#[test]
fn footer_entry_free_regions() {
    let env = Env::new();
    let valid = env.e();
    control(&env, &valid);
    let footer_no = valid.n_pages() - 1;
    let rd_pages = valid.footer.rd.unwrap().pages;
    assert_eq!(rd_pages, footer_no, "fixture: the section, then the footer");
    let cases: Vec<(&str, usize, u32)> = vec![
        ("large_first", 0x3C, 1),
        ("large_first", 0x3C, footer_no),
        ("large_first", 0x3C, footer_no + 1),
        ("large_first", 0x3C, u32::MAX),
        ("filter_first", 0x50, 1),
        ("filter_first", 0x50, rd_pages),
        ("filter_first", 0x50, footer_no + 1),
        ("filter_first", 0x50, u32::MAX),
        ("index_first", 0x64, 0),
        ("index_first", 0x64, 1),
        ("index_first", 0x64, rd_pages - 1),
        ("index_first", 0x64, rd_pages + 1),
        ("index_first", 0x64, u32::MAX),
    ];
    for (name, at, v) in cases {
        let mut t = valid.clone();
        t.poke_footer(|b| put32(b, at, v));
        hostile(
            &env,
            &valid,
            &t,
            &format!("entry-free, {name} {v} (footer_no {footer_no}, rd_pages {rd_pages})"),
        );
    }
}

// ---------------------------------------------------------------------------
// Pages
// ---------------------------------------------------------------------------

/// Damaged section pages: `used`, the padding, the reserved word, the page
/// type, two pages swapped, and a page of another table.
#[test]
fn section_pages() {
    let env = Env::new();
    for valid in [env.t(), env.e()] {
        control(&env, &valid);
        let tag = if valid.model.is_empty() {
            "entry-free"
        } else {
            "entries"
        };
        let last = valid.rd.len() as u32 - 1;
        let last_used = le32(&valid.pages[(valid.rd.start + last) as usize], 0);
        let mut cases: Vec<(String, RdTable)> = Vec::new();
        let mut poke = |w: &str, i: u32, f: &dyn Fn(&mut PageBuf)| {
            let mut t = valid.clone();
            t.poke_section(i, f);
            cases.push((format!("{tag}: {w}"), t));
        };
        poke("a non-last page with used 4,063", 0, &|b| put32(b, 0, 4063));
        poke("a non-last page with used 0", 1, &|b| put32(b, 0, 0));
        poke("the last page with used 0", last, &|b| put32(b, 0, 0));
        poke("used 4,065", last, &|b| put32(b, 0, 4065));
        poke("used 0xFFFF_FFFF", last, &|b| put32(b, 0, u32::MAX));
        poke("a non-zero byte just after used", last, &|b| {
            b[8 + last_used as usize] = 1;
        });
        poke("a non-zero byte at 0xFE7", last, &|b| b[0xFE7] = 1);
        poke("a non-zero reserved word at 0x04", 0, &|b| put32(b, 4, 1));
        poke("the last page's used one short", last, &|b| {
            put32(b, 0, last_used - 1)
        });
        drop(poke);
        // Page type 2.
        let mut t = valid.clone();
        let p = t.rd.start;
        seal_page(&mut t.pages[p as usize], &t.id.clone(), p, 2);
        cases.push((format!("{tag}: page type 2 in the section"), t));
        // Two pages swapped, each keeping its own page_no.
        let mut t = valid.clone();
        t.pages.swap(t.rd.start as usize, t.rd.start as usize + 1);
        cases.push((format!("{tag}: two section pages swapped"), t));
        // A section page of another table: as it is, then resealed with the
        // other table's object_id under this table's seed.
        let mut other_id = valid.id;
        other_id.object_id += 1;
        other_id.nonce ^= 0x5555;
        let other = rd_table(&valid.model, &o(), other_id, &valid.frags);
        let mut t = valid.clone();
        t.pages[t.rd.start as usize] = other.pages[other.rd.start as usize];
        cases.push((format!("{tag}: another table's section page, as it is"), t));
        let mut t = valid.clone();
        let p = t.rd.start as usize;
        put64(&mut t.pages[p], 0xFE8, other_id.object_id);
        reseal(&mut t.pages[p], seed_of(&valid.id));
        cases.push((format!("{tag}: a section page naming another object_id"), t));
        for (what, t) in cases {
            hostile(&env, &valid, &t, &what);
        }
    }
}

// ---------------------------------------------------------------------------
// Stream
// ---------------------------------------------------------------------------

/// Non-canonical lists with matching totals.
#[test]
fn stream_records() {
    let env = Env::new();
    let k1025 = vec![b'b'; 1025];
    let mut k1025e = k1025.clone();
    k1025e[1024] = b'c';
    let lists: Vec<(&str, Vec<Frag>)> = vec![
        (
            "overlapping fragments",
            vec![fr(b"a", Some(b"c"), &[5]), fr(b"b", Some(b"d"), &[6])],
        ),
        (
            "unsorted fragments",
            vec![fr(b"c", Some(b"d"), &[5]), fr(b"a", Some(b"b"), &[6])],
        ),
        ("start = end", vec![fr(b"a", Some(b"a"), &[5])]),
        ("start > end", vec![fr(b"b", Some(b"a"), &[5])]),
        (
            "an unbounded fragment that is not last",
            vec![fr(b"a", None, &[5]), fr(b"b", Some(b"c"), &[6])],
        ),
        ("a 1,025-byte start", vec![fr(&k1025, None, &[5])]),
        ("a 1,025-byte end", vec![fr(b"a", Some(&k1025e), &[5])]),
        (
            "n_seqs 0",
            vec![fr(b"a", Some(b"b"), &[]), fr(b"c", Some(b"d"), &[5])],
        ),
        ("an ascending list", vec![fr(b"a", Some(b"b"), &[3, 5])]),
        ("a repeated sequence", vec![fr(b"a", Some(b"b"), &[5, 5])]),
        (
            "a sequence above MAX_SEQ, rd_max_seq equal to it",
            vec![fr(b"a", Some(b"b"), &[MAX_SEQ + 1, 5])],
        ),
    ];
    for model in [m50(), Model::default()] {
        let valid = env.listed(
            &model,
            &[fr(b"a", Some(b"b"), &[5]), fr(b"c", Some(b"d"), &[6])],
        );
        control(&env, &valid);
        let tag = if model.is_empty() {
            "entry-free"
        } else {
            "entries"
        };
        for (what, l) in &lists {
            let t = env.listed(&model, l);
            hostile(&env, &valid, &t, &format!("{tag}: {what}"));
        }
    }
}

/// Footer sequence bounds and totals that disagree with a valid stream.
#[test]
fn stream_against_the_footer() {
    let env = Env::new();
    let l = vec![
        fr(b"a", Some(b"b"), &[9, 5]),
        fr(b"c", Some(b"d"), &[7, 3]),
        fr(b"e", Some(b"f"), &[8]),
    ];
    for model in [m50(), Model::default()] {
        let valid = env.listed(&model, &l);
        control(&env, &valid);
        let tag = if model.is_empty() {
            "entry-free"
        } else {
            "entries"
        };
        let s = stream(&l);
        let good = valid.footer.rd.unwrap();
        let cases: Vec<(&str, FooterRd)> = vec![
            (
                "a sequence below rd_min_seq (5 attained)",
                FooterRd { min_seq: 5, ..good },
            ),
            (
                "a sequence above rd_max_seq (8 attained)",
                FooterRd { max_seq: 8, ..good },
            ),
            ("rd_min_seq not attained", FooterRd { min_seq: 2, ..good }),
            (
                "rd_max_seq not attained",
                FooterRd {
                    max_seq: 10,
                    ..good
                },
            ),
            (
                "rd_seqs one more than the stream's",
                FooterRd {
                    seqs: good.seqs + 1,
                    ..good
                },
            ),
            (
                "rd_seqs one less than the stream's",
                FooterRd {
                    seqs: good.seqs - 1,
                    ..good
                },
            ),
            (
                "rd_key_bytes one more",
                FooterRd {
                    key_bytes: good.key_bytes + 1,
                    ..good
                },
            ),
            (
                "rd_key_bytes one less",
                FooterRd {
                    key_bytes: good.key_bytes - 1,
                    ..good
                },
            ),
            (
                "one record too few",
                FooterRd {
                    fragments: good.fragments + 1,
                    ..good
                },
            ),
            (
                "one record too many",
                FooterRd {
                    fragments: good.fragments - 1,
                    ..good
                },
            ),
        ];
        for (what, rd) in cases {
            let t = env.raw(&model, &l, &s, rd);
            hostile(&env, &valid, &t, &format!("{tag}: {what}"));
        }
        // A sequence above MAX_SEQ with rd_max_seq <= MAX_SEQ.
        let big = vec![fr(b"a", Some(b"b"), &[MAX_SEQ + 1, 5])];
        let sb = stream(&big);
        let rd = FooterRd {
            max_seq: MAX_SEQ,
            ..footer_rd(&big, pages_for(sb.len()))
        };
        let t = env.raw(&model, &big, &sb, rd);
        hostile(
            &env,
            &valid,
            &t,
            &format!("{tag}: a sequence above MAX_SEQ, rd_max_seq MAX_SEQ"),
        );
    }
}

/// Non-canonical varints and streams that end inside a record.
#[test]
fn stream_bytes() {
    let env = Env::new();
    let mut long = vec![b'k'; 200];
    long[199] = b'a';
    let mut long_e = long.clone();
    long_e[199] = b'b';
    let l = vec![
        fr(b"a", Some(b"b"), &[9, 5]),
        fr(&long, Some(&long_e), &[7, 3]),
    ];
    for model in [m50(), Model::default()] {
        let valid = env.listed(&model, &l);
        control(&env, &valid);
        let tag = if model.is_empty() {
            "entry-free"
        } else {
            "entries"
        };
        let good = valid.footer.rd.unwrap();
        let first = record(&l[0]);
        let second = record(&l[1]);
        let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();
        // The first record is [1, 1, 2, a, b, 9, 5]: lengths one byte each.
        let mut r = vec![0x81, 0x00];
        r.extend_from_slice(&first[1..]);
        cases.push(("a non-canonical start_len", [r, second.clone()].concat()));
        let mut r = vec![first[0], 0x81, 0x00];
        r.extend_from_slice(&first[2..]);
        cases.push(("a non-canonical end_len", [r, second.clone()].concat()));
        let mut r = first[..2].to_vec();
        r.extend_from_slice(&[0x82, 0x00]);
        r.extend_from_slice(&first[3..]);
        cases.push(("a non-canonical n_seqs", [r, second.clone()].concat()));
        // The second record's start_len (200) is a two-byte varint.
        cases.push((
            "a stream ending inside a varint",
            [first.clone(), second[..1].to_vec()].concat(),
        ));
        cases.push((
            "a stream ending inside the keys",
            [first.clone(), second[..105].to_vec()].concat(),
        ));
        cases.push((
            "a stream ending inside the sequences",
            [first.clone(), second[..second.len() - 3].to_vec()].concat(),
        ));
        cases.push((
            "one trailing byte after the last record",
            [first.clone(), second.clone(), vec![0]].concat(),
        ));
        for (what, s) in cases {
            let rd = FooterRd {
                pages: pages_for(s.len()),
                ..good
            };
            let t = env.raw(&model, &l, &s, rd);
            hostile(&env, &valid, &t, &format!("{tag}: {what}"));
        }
    }
}

/// Touching fragments with equal lists.
#[test]
fn stream_touching_equal_lists() {
    named::stream_touching_equal_lists();
}

// ---------------------------------------------------------------------------
// Manifest
// ---------------------------------------------------------------------------

/// A store holding table 100 (`t`) under the raw manifest record `raw`
/// (which names the level).
fn store_raw(env: &Env, t: &RdTable, raw: Vec<u8>, last: u64) -> SimFs {
    let fs = env.base.fork();
    store::write_table(&fs, 100, &t.pages);
    store::add_tables(&fs, &[], &[raw], last, Wal::Empty(90));
    fs
}

/// A tag 8 record that breaks the manifest's own rules is `Corruption` at
/// `Db::open`, at L0 and at L1, read-write and read-only.
#[test]
fn manifest_record_rules() {
    use rdel_fmt_util::tag8::{Rd8, tag8_raw};
    let env = Env::new();
    let valid = env.t();
    let good = valid.meta();
    let r = good.rd.unwrap();
    let rd8 = Rd8 {
        bound_flags: r.bound_flags,
        fragments: r.fragments,
        min_seq: r.min_seq,
        max_seq: r.max_seq,
        covered: 0,
    };
    let last = 7000;
    for level in [0u8, 1] {
        let fs = store_raw(&env, &valid, tag8_raw(level, &good, rd8), last);
        store::open(&fs, store::opts()).unwrap_or_else(|e| panic!("control L{level}: {e}"));
    }
    let mut cases: Vec<(&str, TableMeta, Rd8)> = Vec::new();
    for f in [3u8, 4, 0x80] {
        cases.push((
            "bound_flags above 2",
            good.clone(),
            Rd8 {
                bound_flags: f,
                ..rd8
            },
        ));
    }
    // `good` is unbounded (`frags3` ends with `[zz, ∞)`): its `largest` is
    // empty, so the case sets one.
    assert_eq!((rd8.bound_flags, good.largest.len()), (2, 0), "fixture");
    let mut m = good.clone();
    m.largest = b"zz".to_vec();
    cases.push((
        "bound_flags 2 with a non-empty largest",
        m,
        Rd8 {
            bound_flags: 2,
            ..rd8
        },
    ));
    let mut m = good.clone();
    m.largest = m.smallest.clone();
    cases.push((
        "bound_flags 1 with smallest = largest",
        m,
        Rd8 {
            bound_flags: 1,
            ..rd8
        },
    ));
    // A `largest` below `smallest` (`a000x..`). Swapping the two would give
    // `smallest` empty, below the old smallest: an ordered pair.
    let mut m = good.clone();
    m.largest = b"a".to_vec();
    assert!(m.smallest > m.largest, "fixture");
    cases.push((
        "bound_flags 1 with smallest > largest",
        m.clone(),
        Rd8 {
            bound_flags: 1,
            ..rd8
        },
    ));
    cases.push((
        "bound_flags 0 with smallest > largest",
        m,
        Rd8 {
            bound_flags: 0,
            ..rd8
        },
    ));
    cases.push((
        "rd_fragments 0",
        good.clone(),
        Rd8 {
            fragments: 0,
            ..rd8
        },
    ));
    cases.push((
        "rd_min_seq > rd_max_seq",
        good.clone(),
        Rd8 {
            min_seq: rd8.max_seq + 1,
            ..rd8
        },
    ));
    cases.push(("rd_min_seq 0", good.clone(), Rd8 { min_seq: 0, ..rd8 }));
    cases.push((
        "rd_max_seq > MAX_SEQ",
        good.clone(),
        Rd8 {
            max_seq: MAX_SEQ + 1,
            ..rd8
        },
    ));
    let mut m = good.clone();
    m.entries = 0;
    m.min_seq = 1;
    m.max_seq = 1;
    cases.push(("entries 0 with a non-zero min_seq", m, rd8));
    let mut m = good.clone();
    m.entries = 0;
    m.min_seq = 0;
    cases.push(("entries 0 with a non-zero max_seq", m, rd8));
    let mut m = good.clone();
    m.entries = 0;
    m.min_seq = 0;
    m.max_seq = 0;
    cases.push((
        "entries 0 with bound_flags 0",
        m,
        Rd8 {
            bound_flags: 0,
            ..rd8
        },
    ));
    for (what, m, rd) in cases {
        for level in [0u8, 1] {
            let fs = store_raw(&env, &valid, tag8_raw(level, &m, rd), last);
            for ro in [false, true] {
                let r = no_panic(|| {
                    if ro {
                        store::open_ro(&fs, store::opts()).map(|_| ())
                    } else {
                        store::open(&fs, store::opts()).map(|_| ())
                    }
                })
                .unwrap_or_else(|p| panic!("{what} L{level}: panicked: {p}"));
                named::expect_corruption(&r, &format!("{what} (L{level}, read-only {ro})"));
            }
        }
    }
}

/// The footer flag against the record's tag, and `rd_fragments`, `rd_min_seq`
/// or `rd_max_seq` that disagree with the table, at L0 (at `Db::open`) and at
/// L1 (at the first read that loads the table).
#[test]
fn manifest_disagrees_with_the_table() {
    let env = Env::new();
    let flagged = env.t();
    let plain = env.plain();
    let mut cases: Vec<(&str, &RdTable, TableMeta, bool)> = Vec::new();
    let mut m = plain.meta();
    m.rd = Some(flagged.meta().rd.unwrap());
    m.largest = m.largest.iter().copied().chain([0]).collect();
    m.rd.as_mut().unwrap().bound_flags = 1;
    cases.push(("a tag 8 record for an unflagged table", &plain, m, true));
    let mut m = flagged.meta();
    m.rd = None;
    m.smallest = flagged.footer.smallest.clone();
    m.largest = flagged.footer.largest.clone();
    cases.push(("a tag 7 record for a flagged table", &flagged, m, false));
    let good = flagged.meta();
    type Change = fn(&mut gluon_storage::manifest::TableRd);
    let changes: [(&str, Change); 6] = [
        ("rd_fragments one more", |r| r.fragments += 1),
        ("rd_fragments one less", |r| r.fragments -= 1),
        ("rd_min_seq one less", |r| r.min_seq -= 1),
        ("rd_min_seq one more", |r| r.min_seq += 1),
        ("rd_max_seq one more", |r| r.max_seq += 1),
        ("rd_max_seq one less", |r| r.max_seq -= 1),
    ];
    for (what, f) in changes {
        let mut m = good.clone();
        f(m.rd.as_mut().unwrap());
        cases.push((what, &flagged, m, true));
    }
    for level in [0u8, 1] {
        let fs = named::store_with(&env.base, &flagged, level, good.clone(), true);
        let db = store::open(&fs, store::shell_opts()).unwrap_or_else(|e| panic!("control: {e}"));
        assert_eq!(db.get(b"m010").unwrap(), Some(b"val10".to_vec()), "control");
        for (what, t, m, tag8) in &cases {
            let fs = named::store_with(&env.base, t, level, m.clone(), *tag8);
            named::engine_refuses(&fs, level, &format!("L{level}: {what}"));
        }
    }
}

/// A record whose bounds disagree with the table (`manifest_bounds_disagree`).
#[test]
fn manifest_bounds_disagree() {
    named::manifest_bounds_disagree();
}
