//! Slice CD fix round, review finding 1 (major): scans decode only the
//! values they return (design 06 §5.2 "Scans and iterators", §5.5; the
//! ruling of 2026-12-21: "decode lazily, only for the version actually
//! returned, when `value()` is first called; compaction decodes only the
//! entries it keeps").
//!
//! The fixtures are `tests/cc_util`'s packed store and `tests/cd_util`'s
//! several-table store (read both module docs). The **multi-version
//! store** ([`mv_store`]) is two L0 tables holding the same
//! [`MV_KEYS`] keys, every value packed in both (kind 2 and kind 5), the
//! newer table's values different from the older one's; a snapshot taken
//! before raw overwrites of every other key in the memtable gives a read
//! with hidden versions on both sides (newer than the snapshot, and older
//! than what it returns).
//!
//! - **Decodes equal the packed values returned** (the decode counter,
//!   `Db::decoder_pool_stats().decodes`): forward and reverse full scans,
//!   `Db::scan`, at the latest seq and at the snapshot; `seek` followed by
//!   `value()` decodes exactly one value, and `value()` twice still one.
//! - **Nothing returned, nothing decoded:** `IterOptions::keys_only`, an
//!   iteration that calls only `key()`, and a `seek` with no `value()`
//!   decode 0.
//! - **A bad value fails only the reads that reach it:** with an F7 plant
//!   (`raw_len + 1`, kind 2) or an F9 plant (a trailing byte, kind 5) at
//!   key `k`, on runs and ILV, one source (L1) and two (L0 over an L1
//!   underlay), these succeed and return exactly the model's pairs:
//!   `iter(upper_bound(k))`, `Db::scan(b"", Some(k), MAX)`,
//!   `Db::scan(b"", None, n)` with `n` the live entries before `k`, and a
//!   reverse walk with `lower_bound(k + "\0")`. A read that reaches `k`
//!   fails there with `Corruption`, having returned exactly the pairs
//!   before it, and never a wrong value.
//! - **Compaction** over the multi-version store (every key overwritten
//!   once) decodes no more values than it keeps (a counter, not timing).
//!
//! # How a lazy-decode error surfaces (ruling, after RocksDB's iterator status)
//!
//! `DbIter::value(&self) -> Option<&[u8]>` decodes on its first call for
//! the current entry. If the decode fails it returns `None` and the
//! iterator records a sticky `Corruption`; the next `next`, `prev` or
//! `seek*` returns that `Err(Corruption)`, and no further entries are
//! yielded. A wrong byte is never lent. `Db::scan` returns
//! `Err(Corruption)` when it reaches the bad value. So a walk that
//! reaches the bad value fails there exactly when `value()` is `None` on
//! `k` while the iterator is valid, and the following step returns
//! `Err(Corruption)` with the iterator then lending no entry. (The shared
//! `cd_util::pair` follows the same contract for `cd_util::scan_all` and
//! `cd_scan`'s walks.)
//!
//! Seeds: none (every fixture is fixed). Every failure names its fixture.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test cd_lazy_decode`.

mod audit_util;
mod cc_util;
mod cd_util;
mod verify_util;

use gluon_storage::db::ValueLayout;
use gluon_storage::fs::SimRng;
use gluon_storage::{Db, Error, IterOptions, WriteBatch};

use cc_util::*;
use cd_util::*;

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

// ───────────────────────────── walks ─────────────────────────────

/// How a walk ended.
#[derive(Debug)]
enum End {
    /// The iterator became invalid with no error.
    Done,
    /// A positioning call failed.
    Err(Error),
    /// `value()` was `None` while the iterator was valid on `key`; `step`
    /// is what the following `next` (or `prev`) returned, and `lends`
    /// whether the iterator then still lent an entry (valid, with a value).
    NoValue {
        key: Vec<u8>,
        step: gluon_storage::Result<()>,
        lends: bool,
    },
    /// A panic, with its text.
    Panic(String),
}

/// A forward walk under `o` from `seek_to_first`: every pair it lends
/// (`key()`, then `value()`), and how it ended.
fn walk_fwd(db: &Db, o: IterOptions<'_>) -> (Pairs, End) {
    walk(db, o, false)
}

/// A reverse walk under `o` from `seek_to_last`.
fn walk_rev(db: &Db, o: IterOptions<'_>) -> (Pairs, End) {
    walk(db, o, true)
}

fn walk(db: &Db, o: IterOptions<'_>, rev: bool) -> (Pairs, End) {
    let mut out = Vec::new();
    let end = match no_panic(|| {
        let mut it = match db.iter(o) {
            Ok(it) => it,
            Err(e) => return End::Err(e),
        };
        let mut r = if rev {
            it.seek_to_last()
        } else {
            it.seek_to_first()
        };
        loop {
            if let Err(e) = r {
                return End::Err(e);
            }
            if !it.valid() {
                return End::Done;
            }
            let k = it.key().expect("valid: a key").to_vec();
            match it.value() {
                Some(v) => out.push((k, v.to_vec())),
                None => {
                    let step = if rev { it.prev() } else { it.next() };
                    let lends = it.valid() && it.value().is_some();
                    return End::NoValue {
                        key: k,
                        step,
                        lends,
                    };
                }
            }
            r = if rev { it.prev() } else { it.next() };
        }
    }) {
        Ok(e) => e,
        Err(p) => End::Panic(p),
    };
    (out, end)
}

#[track_caller]
fn same(what: &str, got: &Pairs, want: &Pairs) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            g == w,
            "{what}: entry {i}: {} ({} B), want {} ({} B)",
            show(&g.0),
            g.1.len(),
            show(&w.0),
            w.1.len()
        );
    }
    assert_eq!(got.len(), want.len(), "{what}: entries");
}

/// The walk ended with no error and lent exactly `want`.
#[track_caller]
fn done(what: &str, (got, end): (Pairs, End), want: &Pairs) {
    match end {
        End::Done => {}
        End::Err(e) => panic!("{what}: failed after {} entries: {e}", got.len()),
        End::NoValue { key, .. } => panic!(
            "{what}: value() None while valid on {} after {} entries",
            show(&key),
            got.len()
        ),
        End::Panic(p) => panic!("{what}: panicked: {p}"),
    }
    same(what, &got, want);
}

/// The walk lent exactly `want` (every pair before `bad`), then failed
/// there by the ruling (see the module docs): `value()` `None` on `bad`,
/// the following step `Err(Corruption)`, and no entry lent after it.
#[track_caller]
fn fails_at(what: &str, (got, end): (Pairs, End), want: &Pairs, bad: &[u8]) {
    same(
        &format!("{what}: the pairs before the bad value"),
        &got,
        want,
    );
    match end {
        End::NoValue { key, step, lends } => {
            assert!(
                key == bad,
                "{what}: value() None on {}, want on the bad key {}",
                show(&key),
                show(bad)
            );
            match step {
                Err(Error::Corruption(_)) => {}
                Err(e) => panic!(
                    "{what}: value() None on the bad key, then the step: want Corruption, got {e}"
                ),
                Ok(()) => panic!(
                    "{what}: value() None on the bad key, then the step returned Ok (want the sticky Corruption)"
                ),
            }
            assert!(
                !lends,
                "{what}: the iterator lent an entry after the sticky Corruption"
            );
        }
        End::Done => panic!("{what}: reached the bad value and returned no error"),
        End::Err(e) => panic!(
            "{what}: a positioning call failed with {e}, want value() None on the bad key {} then Err(Corruption) from the next step",
            show(bad)
        ),
        End::Panic(p) => panic!("{what}: panicked: {p}"),
    }
}

#[track_caller]
fn scan_ok(what: &str, r: Result<gluon_storage::Result<Pairs>, String>, want: &Pairs) {
    match r {
        Err(p) => panic!("{what}: panicked: {p}"),
        Ok(Err(e)) => panic!("{what}: {e}"),
        Ok(Ok(got)) => same(what, &got, want),
    }
}

#[track_caller]
fn scan_corrupt(what: &str, r: Result<gluon_storage::Result<Pairs>, String>) {
    match r {
        Err(p) => panic!("{what}: panicked: {p}"),
        Ok(Err(Error::Corruption(_))) => {}
        Ok(Err(e)) => panic!("{what}: want Corruption, got {e}"),
        Ok(Ok(v)) => panic!("{what}: want Corruption, got Ok with {} entries", v.len()),
    }
}

/// Failures collected across a test's fixtures and clauses (each check's
/// panic text), reported together when the test ends, so one run shows
/// every fixture's result. Fixture checks still panic at once.
#[derive(Default)]
struct Fails(Vec<String>);

impl Fails {
    fn check(&mut self, f: impl FnOnce()) {
        if let Err(p) = no_panic(f) {
            self.0.push(p);
        }
    }

    #[track_caller]
    fn finish(self) {
        let n = self.0.len();
        assert!(
            n == 0,
            "{n} checks failed:\n{}",
            self.0
                .iter()
                .take(40)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
}

/// Decodes `f` caused (the store's decode counter).
fn counted<T>(db: &Db, f: impl FnOnce() -> T) -> (T, u64) {
    let d0 = decodes(db);
    let r = f();
    (r, decodes(db) - d0)
}

// ───────────────────────────── the multi-version store ─────────────────────────────

/// Keys of the multi-version store.
const MV_KEYS: u64 = 40;

/// Key `i`'s value in table `t` (0 older, 1 newer): by `i mod 3`, a
/// 150-250 B noise unit repeated to 700-1,400 B (kind 2 with or without a
/// dictionary), 1,500-3,000 B of text, or 6,000-9,000 B of text (kind 5).
fn mv_value(i: u64, t: u64) -> Vec<u8> {
    let mut r = SimRng::new(0xCD_1A2E_0000 ^ (t << 32) ^ i);
    match i % 3 {
        0 => {
            let unit = 150 + r.below(100) as usize;
            let u = noise(&mut r, unit);
            let n = 700 + r.below(700) as usize;
            u.iter().copied().cycle().take(n).collect()
        }
        1 => {
            let n = 1_500 + r.below(1_500) as usize;
            text(&mut r, n)
        }
        _ => {
            let n = 6_000 + r.below(3_000) as usize;
            text(&mut r, n)
        }
    }
}

/// Two L0 tables, oldest first, both holding keys `0..MV_KEYS`, each
/// with its own dictionary (`dict`) or none; every value packed in both.
fn mv_store(layout: ValueLayout, dict: bool) -> Multi {
    let tables: Vec<TableSpec> = (0..2u64)
        .map(|t| {
            let ents = (0..MV_KEYS).map(|i| (key(i), mv_value(i, t))).collect();
            (ents, dict.then(|| dict_of(20_000, 0xA0 + t)))
        })
        .collect();
    let what = format!(
        "two L0 tables with the same {MV_KEYS} keys, {layout:?}, {}",
        if dict {
            "a dictionary each"
        } else {
            "no dictionary"
        }
    );
    let m = several_tables(layout, &tables, Twin::Packed, &what);
    for (t, rp) in m.tables.iter().enumerate() {
        assert_eq!(
            rp.ents.len() as u64,
            MV_KEYS,
            "{what}: fixture: table {t}'s entries"
        );
        assert!(
            rp.ents.iter().all(Ent::is_packed),
            "{what}: fixture: every value of table {t} is packed"
        );
        assert!(
            rp.ents.iter().any(Ent::is_kind2) && rp.ents.iter().any(Ent::is_kind5),
            "{what}: fixture: table {t} holds kind 2 and kind 5 values"
        );
    }
    m
}

fn mv_specs() -> Vec<(ValueLayout, bool)> {
    vec![
        (ValueLayout::Runs, true),
        (ValueLayout::Runs, false),
        (ilv4(), true),
        (ilv4(), false),
    ]
}

/// The raw value key `i` is overwritten with in the memtable.
fn mem_value(i: u64) -> Vec<u8> {
    format!("memtable value {i}").into_bytes()
}

// ───────────────────────────── decodes ─────────────────────────────

/// Ruling (finding 1): every read decodes exactly the packed values it
/// returns. Forward and reverse full scans and `Db::scan` over two tables
/// holding the same packed keys decode each returned value once (not the
/// older table's hidden versions); `seek` + `value()` decodes one;
/// `value()` called twice is still one decode. Then a snapshot, and every
/// other key overwritten in the memtable (raw): at the latest seq the
/// reads decode only the packed values still returned; at the snapshot,
/// every one (hidden on both sides: the memtable's newer versions and the
/// older table's).
#[test]
fn reads_decode_only_the_versions_they_return() {
    let mut fails = Fails::default();
    for (layout, dict) in mv_specs() {
        let m = mv_store(layout, dict);
        let what = m.what.clone();
        let db = m.open(m.opts.clone());
        let newest = live(&m.model);
        let n = newest.len() as u64;
        let mut back = newest.clone();
        back.reverse();

        let (r, d) = counted(&db, || walk_fwd(&db, IterOptions::default()));
        fails.check(|| {
            done(&format!("{what}: forward scan"), r, &newest);
        });
        fails.check(|| {
            assert_eq!(
                d, n,
                "{what}: a forward scan returning {n} packed values decodes {d}"
            );
        });
        let (r, d) = counted(&db, || walk_rev(&db, IterOptions::default()));
        fails.check(|| {
            done(&format!("{what}: reverse scan"), r, &back);
        });
        fails.check(|| {
            assert_eq!(
                d, n,
                "{what}: a reverse scan returning {n} packed values decodes {d}"
            );
        });
        let (r, d) = counted(&db, || no_panic(|| db.scan(b"", None, usize::MAX)));
        fails.check(|| {
            scan_ok(&format!("{what}: Db::scan"), r, &newest);
        });
        fails.check(|| {
            assert_eq!(
                d, n,
                "{what}: Db::scan returning {n} packed values decodes {d}"
            );
        });

        // seek + value(): one decode each; value() twice: still one.
        let mut it = db.iter(IterOptions::default()).expect("iter");
        for (k, v) in &newest {
            let w = format!("{what}: seek {} then value()", show(k));
            let ((), d) = counted(&db, || {
                it.seek(k).unwrap_or_else(|e| panic!("{w}: {e}"));
                fails.check(|| {
                    assert_eq!(it.key(), Some(&k[..]), "{w}: positioned");
                });
                fails.check(|| {
                    assert!(it.value() == Some(&v[..]), "{w}: the value");
                });
                fails.check(|| {
                    assert!(it.value() == Some(&v[..]), "{w}: value() again");
                });
            });
            fails.check(|| {
                assert_eq!(
                    d, 1,
                    "{w}: decodes {d}: want 1 (the returned version, once; not each source's head)"
                );
            });
        }
        drop(it);

        // A snapshot, then every even key overwritten in the memtable.
        let snap = db.snapshot();
        let mut b = WriteBatch::new();
        for i in (0..MV_KEYS).step_by(2) {
            b.put(&key(i), &mem_value(i));
        }
        db.write(&b, true).expect("write");
        let latest: Pairs = (0..MV_KEYS)
            .map(|i| {
                let v = if i % 2 == 0 {
                    mem_value(i)
                } else {
                    m.model[&key(i)].clone().expect("live")
                };
                (key(i), v)
            })
            .collect();
        let packed_latest = MV_KEYS / 2;
        let mut latest_back = latest.clone();
        latest_back.reverse();

        let (r, d) = counted(&db, || walk_fwd(&db, IterOptions::default()));
        fails.check(|| {
            done(&format!("{what}: forward scan, latest"), r, &latest);
        });
        fails.check(|| {
        assert_eq!(
            d, packed_latest,
            "{what}: a forward scan at the latest seq returns {packed_latest} packed values, decodes {d}"
        );
        });
        let (r, d) = counted(&db, || walk_rev(&db, IterOptions::default()));
        fails.check(|| {
            done(&format!("{what}: reverse scan, latest"), r, &latest_back);
        });
        fails.check(|| {
        assert_eq!(
            d, packed_latest,
            "{what}: a reverse scan at the latest seq returns {packed_latest} packed values, decodes {d}"
        );
        });
        let (r, d) = counted(&db, || no_panic(|| db.scan(b"", None, usize::MAX)));
        fails.check(|| {
            scan_ok(&format!("{what}: Db::scan, latest"), r, &latest);
        });
        fails.check(|| {
        assert_eq!(
            d, packed_latest,
            "{what}: Db::scan at the latest seq returns {packed_latest} packed values, decodes {d}"
        );
        });

        let at = IterOptions::default().snapshot(&snap);
        let (r, d) = counted(&db, || walk_fwd(&db, at));
        fails.check(|| {
            done(&format!("{what}: forward scan at the snapshot"), r, &newest);
        });
        fails.check(|| {
            assert_eq!(
                d, n,
                "{what}: a forward scan at the snapshot returns {n} packed values, decodes {d}"
            );
        });
        let (r, d) = counted(&db, || walk_rev(&db, at));
        fails.check(|| {
            done(&format!("{what}: reverse scan at the snapshot"), r, &back);
        });
        fails.check(|| {
            assert_eq!(
                d, n,
                "{what}: a reverse scan at the snapshot returns {n} packed values, decodes {d}"
            );
        });
        let (r, d) = counted(&db, || {
            no_panic(|| db.scan_at(&snap, b"", None, usize::MAX))
        });
        fails.check(|| {
            scan_ok(&format!("{what}: Db::scan_at"), r, &newest);
        });
        fails.check(|| {
            assert_eq!(
                d, n,
                "{what}: Db::scan_at returns {n} packed values, decodes {d}"
            );
        });
        // A bounded scan at the snapshot: [key 10, key 30), 20 values.
        let (lo, hi) = (key(10), key(30));
        let mid: Pairs = newest
            .iter()
            .filter(|(k, _)| *k >= lo && *k < hi)
            .cloned()
            .collect();
        let (r, d) = counted(&db, || walk_fwd(&db, at.lower_bound(&lo).upper_bound(&hi)));
        fails.check(|| {
            done(
                &format!("{what}: [key 10, key 30) at the snapshot"),
                r,
                &mid,
            );
        });
        fails.check(|| {
            assert_eq!(
                d,
                mid.len() as u64,
                "{what}: a bounded scan returning {} packed values decodes {d}",
                mid.len()
            );
        });
        drop(snap);
        db.close().expect("close");
    }
    fails.finish();
}

/// Ruling (finding 1): a read that returns no value decodes nothing:
/// `IterOptions::keys_only` forward and reverse; a default iterator whose
/// caller reads only `key()`, forward and reverse; and `seek` with no
/// `value()`.
#[test]
fn reads_that_return_no_value_decode_nothing() {
    let mut fails = Fails::default();
    for (layout, dict) in mv_specs() {
        let m = mv_store(layout, dict);
        let what = m.what.clone();
        let db = m.open(m.opts.clone());
        let keys: Vec<Vec<u8>> = live(&m.model).into_iter().map(|p| p.0).collect();
        let mut back = keys.clone();
        back.reverse();
        for (label, o) in [
            ("keys_only", IterOptions::default().keys_only()),
            ("key()-only", IterOptions::default()),
        ] {
            for rev in [false, true] {
                let w = format!(
                    "{what}: {label} {} scan",
                    if rev { "reverse" } else { "forward" }
                );
                let (got, d) = counted(&db, || {
                    let mut it = db.iter(o).expect("iter");
                    let mut out = Vec::new();
                    let mut r = if rev {
                        it.seek_to_last()
                    } else {
                        it.seek_to_first()
                    };
                    while r.is_ok() && it.valid() {
                        out.push(it.key().unwrap().to_vec());
                        r = if rev { it.prev() } else { it.next() };
                    }
                    r.unwrap_or_else(|e| panic!("{w}: {e}"));
                    out
                });
                fails.check(|| {
                    assert!(
                        got == if rev { back.clone() } else { keys.clone() },
                        "{w}: the keys"
                    );
                });
                fails.check(|| {
                    assert_eq!(d, 0, "{w}: returns no value, decodes {d}");
                });
            }
        }
        let mut it = db.iter(IterOptions::default()).expect("iter");
        let ((), d) = counted(&db, || {
            for k in &keys {
                it.seek(k).expect("seek");
                fails.check(|| {
                    assert_eq!(it.key(), Some(&k[..]), "{what}: seek {}", show(k));
                });
            }
        });
        fails.check(|| {
            assert_eq!(
                d,
                0,
                "{what}: {} seeks with no value() decode {d}",
                keys.len()
            );
        });
        drop(it);
        db.close().expect("close");
    }
    fails.finish();
}

// ───────────────────────────── bounds ─────────────────────────────

/// The index (into `Fixture::packed`) of the packed entry nearest the
/// middle of the key range for which `pred` holds.
fn mid_packed(fx: &Fixture, pred: impl Fn(&Ent) -> bool) -> usize {
    let p = fx.packed();
    let h = p.len() / 2;
    (h..p.len())
        .chain(0..h)
        .find(|&j| pred(p[j]))
        .unwrap_or_else(|| panic!("{}: fixture: no such packed entry", fx.what()))
}

/// Ruling (finding 1): a packed value that fails its decode (F7 on a
/// kind 2 value, F9 on a kind 5 one) at key `k` fails only the reads that
/// return it. On runs and ILV, one source (L1, a dictionary) and two (L0
/// over the L1 underlay, no dictionary), these succeed with exactly the
/// model's pairs: `iter(upper_bound(k))`, `Db::scan(b"", Some(k), MAX)`,
/// `Db::scan(b"", None, n)` (`n` the live entries before `k`), and a
/// reverse walk with `lower_bound(k + "\0")`. Each get but `k`'s
/// succeeds. Reads that reach `k` (`upper_bound(k + "\0")` forward,
/// `lower_bound(k)` reverse, `Db::scan` through `k`, a limit of `n + 1`)
/// fail there with `Corruption`, after exactly the pairs before it.
#[test]
fn a_bad_packed_value_fails_only_the_reads_that_return_it() {
    let mut fails = Fails::default();
    for layout in [ValueLayout::Runs, ilv4()] {
        for (shape, dict) in [(Shape::L1, true), (Shape::L0, false)] {
            let base = packed_store(&Spec::new(shape, layout, dict));
            for (i, plant, rule) in [
                (mid_packed(&base, Ent::is_kind2), Plant::LenPlusOne, "F7"),
                (mid_packed(&base, Ent::is_kind5), Plant::Trailing, "F9"),
            ] {
                let fx = packed_store(&Spec::new(shape, layout, dict).plant(i, plant));
                let bad = fx.nth_packed(i).key.clone();
                let what = format!("{}: {rule} at packed entry {i} ({})", fx.what(), show(&bad));
                let db = fx.open_ok();
                let model = live(&fx.model);
                let before: Pairs = model.iter().filter(|(k, _)| *k < bad).cloned().collect();
                let after: Pairs = model.iter().filter(|(k, _)| *k > bad).cloned().collect();
                assert!(
                    !before.is_empty() && !after.is_empty(),
                    "test bug: {what}: the bad key is at an end"
                );
                let n = before.len();
                let mut past = bad.clone();
                past.push(0);
                let mut after_back = after.clone();
                after_back.reverse();

                // The plant is the only fault: every other get succeeds.
                for (k, v) in &model {
                    if *k != bad {
                        check_get(&db, k, Some(v), false, &what);
                    }
                }
                match no_panic(|| db.get(&bad)) {
                    Ok(Err(Error::Corruption(_))) => {}
                    other => panic!(
                        "{what}: fixture: get of the bad key: want Corruption, got {:?}",
                        other.map(|r| r.map(|v| v.map(|v| v.len())))
                    ),
                }

                // The reads that stop before the bad value.
                fails.check(|| {
                    done(
                        &format!("{what}: iter(upper_bound(k)) forward"),
                        walk_fwd(&db, IterOptions::default().upper_bound(&bad)),
                        &before,
                    );
                });
                fails.check(|| {
                    scan_ok(
                        &format!("{what}: Db::scan(\"\", Some(k), MAX)"),
                        no_panic(|| db.scan(b"", Some(&bad), usize::MAX)),
                        &before,
                    );
                });
                fails.check(|| {
                    scan_ok(
                        &format!("{what}: Db::scan(\"\", None, {n}), the {n} entries before k"),
                        no_panic(|| db.scan(b"", None, n)),
                        &before,
                    );
                });
                fails.check(|| {
                    done(
                        &format!("{what}: iter(lower_bound(k + \"\\0\")) reverse"),
                        walk_rev(&db, IterOptions::default().lower_bound(&past)),
                        &after_back,
                    );
                });

                // The reads that reach it.
                fails.check(|| {
                    fails_at(
                        &format!("{what}: iter(upper_bound(k + \"\\0\")) forward"),
                        walk_fwd(&db, IterOptions::default().upper_bound(&past)),
                        &before,
                        &bad,
                    );
                });
                fails.check(|| {
                    fails_at(
                        &format!("{what}: iter(lower_bound(k)) reverse"),
                        walk_rev(&db, IterOptions::default().lower_bound(&bad)),
                        &after_back,
                        &bad,
                    );
                });
                fails.check(|| {
                    fails_at(
                        &format!("{what}: iter(upper_bound(k + \"\\0\")) reverse"),
                        walk_rev(&db, IterOptions::default().upper_bound(&past)),
                        &Vec::new(),
                        &bad,
                    );
                });
                fails.check(|| {
                    scan_corrupt(
                        &format!("{what}: Db::scan(\"\", Some(k + \"\\0\"), MAX)"),
                        no_panic(|| db.scan(b"", Some(&past), usize::MAX)),
                    );
                });
                fails.check(|| {
                    scan_corrupt(
                        &format!("{what}: Db::scan(\"\", None, {})", n + 1),
                        no_panic(|| db.scan(b"", None, n + 1)),
                    );
                });
                fails.check(|| {
                    scan_corrupt(
                        &format!("{what}: Db::scan(k, None, 1)"),
                        no_panic(|| db.scan(&bad, None, 1)),
                    );
                });
                db.close().expect("close");
            }
        }
    }
    fails.finish();
}

// ───────────────────────────── compaction ─────────────────────────────

/// Ruling (finding 1): "compaction decodes only the entries it keeps".
/// Compacting the multi-version store (every key in both L0 tables, the
/// older version dropped: no snapshot) decodes at most the
/// [`MV_KEYS`] values it keeps, not the dropped ones; the store then
/// reads the model.
#[test]
fn compaction_decodes_only_the_entries_it_keeps() {
    let mut fails = Fails::default();
    for (layout, dict) in mv_specs() {
        let m = mv_store(layout, dict);
        let what = m.what.clone();
        let db = m.open(m.opts.clone());
        let ((), d) = counted(&db, || {
            db.compact_all()
                .unwrap_or_else(|e| panic!("{what}: compact_all: {e}"))
        });
        let dropped: usize = m.tables[0].ents.len();
        println!(
            "cd_lazy_decode report: {what}: compaction kept {MV_KEYS} packed values, dropped {dropped}: {d} decodes"
        );
        fails.check(|| {
            assert!(
                d <= MV_KEYS,
                "{what}: a compaction that keeps {MV_KEYS} packed values (and drops {dropped} \
             overwritten ones) decodes {d}"
            );
        });
        fails.check(|| {
            assert!(
                db.bad_tables().is_empty(),
                "{what}: the compaction isolated a table: {:?}",
                db.bad_tables()
            );
        });
        fails.check(|| {
            done(
                &format!("{what}: forward scan after the compaction"),
                walk_fwd(&db, IterOptions::default()),
                &live(&m.model),
            );
        });
        db.close().expect("close");
    }
    fails.finish();
}
