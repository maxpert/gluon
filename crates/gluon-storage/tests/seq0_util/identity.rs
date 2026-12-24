//! The engine-level script of `lean_off_identity`, shared with `seq0_canary`
//! (the `Seq0IgnoresOption` canary must fail
//! [`engine_identity_with_lean_off`]).
//!
//! A fixed script on a `SimFs` (puts of values from 0 to 2,000 bytes,
//! overwrites, deletes, a range delete, three flushes, then `compact_all` into
//! the bottom with no snapshot held). With `lean_pages` false it must leave
//! every bottom entry with its original seq (none is 0), no key page with
//! `NO_VEND`, and every table file byte-identical to what the same script
//! wrote before `lean_pages` existed, but for the footer's version:
//! [`MAIN_DIGESTS`] are the XXH3-64 (seed 0) of each table file, by table
//! number, recorded then ([`digests`]). With `lean_pages` true they must
//! differ.

use super::*;

/// `(table number, XXH3-64 seed 0 of the whole file)` of every live table
/// after the script, in table-number order: two L1 tables of 145 and 67
/// entries. Do not change the script, [`opts`], [`key`] or [`val`]: the
/// digests hold for them only.
pub const MAIN_DIGESTS: &[(u64, u64)] =
    &[(0x9, 0xe7f8_d0bd_bea7_7be7), (0xa, 0x8f5a_ee88_db37_173b)];

/// The script's options: [`opts`] with 64 KiB tables, so the bottom holds
/// several.
pub fn script_opts(lean: bool) -> Options {
    let mut o = opts(lean);
    o.table_bytes = 64 << 10;
    o
}

/// Runs the script on a fresh `SimFs`; returns the store (open) and the
/// digests of its live table files.
pub fn run_script(lean: bool) -> (Store, Vec<(u64, u64)>) {
    let mut s = Store::new(script_opts(lean), &format!("identity script, lean {lean}"));
    let len = |i: u64| -> usize {
        match i % 10 {
            0 => 0,
            1..=6 => (1 + (i * 37) % 300) as usize,
            _ => (300 + (i * 131) % 1_700) as usize,
        }
    };
    for i in 0..240u64 {
        let k = key(i);
        let v = if len(i) == 0 {
            Vec::new()
        } else {
            val(&k, i, len(i))
        };
        s.put(&k, &v);
    }
    s.flush();
    for i in (0..240u64).step_by(3) {
        let k = key(i);
        s.put(&k, &val(&k, 1_000 + i, len(i + 1).max(1)));
    }
    for i in (0..240u64).step_by(7) {
        s.del(&key(i));
    }
    s.range(&key(100), Some(&key(120)));
    s.flush();
    for i in 230..260u64 {
        let k = key(i);
        s.put(&k, &val(&k, 2_000 + i, 50));
    }
    // Edge keys: FF bytes, of 1 and 300 bytes.
    s.put(&[0xFF], b"ff");
    s.put(&[0xFF; 300], &val(b"ffff", 7, 90));
    s.flush();
    s.compact_all();
    let digests = digests(&s);
    (s, digests)
}

/// `(number, XXH3-64 seed 0 of the file)` of every live table, by number, the
/// footer's version put back to 2 and its `FORM` fields to 0, which they were
/// when [`MAIN_DIGESTS`] were recorded.
pub fn digests(s: &Store) -> Vec<(u64, u64)> {
    let mut out: Vec<(u64, u64)> = s
        .tables()
        .iter()
        .map(|t| {
            let mut b = file_bytes(&s.fs, &table_path(t.meta.number));
            let f = b.len() - PAGE_SIZE;
            b[f + 0x08] = 2;
            b[f + 0x0C] &= !12;
            b[f + 0x980..f + 0x988].fill(0);
            let sum = xxhash_rust::xxh3::xxh3_64_with_seed(
                &b[f..f + 0xFF8],
                super::identity(&t.meta).seed(),
            );
            b[f + 0xFF8..].copy_from_slice(&sum.to_le_bytes());
            (t.meta.number, xxhash_rust::xxh3::xxh3_64_with_seed(&b, 0))
        })
        .collect();
    out.sort();
    out
}

/// The script with `lean_pages` false writes the recorded bytes.
pub fn engine_identity_with_lean_off() {
    let (s, got) = run_script(false);
    let ts = s.tables();
    assert!(
        ts.iter().all(|t| t.level == ts[0].level),
        "the script leaves one level: {:?}",
        ts.iter().map(|t| t.level).collect::<Vec<_>>()
    );
    assert!(ts.len() >= 2, "test bug: {} bottom tables", ts.len());
    assert_none_zero(&ts, "lean off");
    for t in &ts {
        for h in &t.pages {
            assert_eq!(
                h.flags & NO_VEND,
                0,
                "lean off: table {} key page {} has NO_VEND",
                t.meta.number,
                h.page
            );
        }
    }
    let oldest = s.m.last;
    assert_bottom(
        &all_entries(&ts),
        &expected_bottom(&s.m, oldest, false),
        "lean off",
    );
    s.check_reads(&[], &[key(999)], "lean off");
    assert_eq!(
        got, MAIN_DIGESTS,
        "lean off: table files differ from the recorded ones; got {got:#x?}"
    );
}

/// With `lean_pages` true the same script writes other bytes (seqs zeroed,
/// `NO_VEND` pages), so the identity test can fail.
pub fn engine_lean_on_differs() {
    let (s, got) = run_script(true);
    assert!(!MAIN_DIGESTS.is_empty(), "test bug: no digest recorded");
    for (n, d) in &got {
        assert!(
            !MAIN_DIGESTS.iter().any(|(_, md)| md == d),
            "lean on: table {n} is byte-identical to a recorded one (got {got:#x?})"
        );
    }
    let ts = s.tables();
    assert_all_zero(&ts, "lean on");
    assert_no_vend(&ts, true, "lean on");
    s.check_reads(&[], &[key(999)], "lean on");
}
