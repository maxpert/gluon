//! A script run with `lean_pages` off and on, for `seq0_compaction` and `seq0_canary`
//! (the `Seq0IgnoresOption` canary must fail
//! [`engine_identity_with_lean_off`]).
//!
//! A fixed script on a `SimFs` (puts of values from 0 to 2,000 bytes,
//! overwrites, deletes, a range delete, three flushes, then `compact_all` into
//! the bottom with no snapshot held). With `lean_pages` false it must leave
//! every bottom entry with its original seq (none is 0), with it true at 0.

use super::*;

/// The script's options: [`opts`] with 64 KiB tables, so the bottom holds
/// several.
pub fn script_opts(lean: bool) -> Options {
    let mut o = opts(lean);
    o.table_bytes = 64 << 10;
    o
}

/// Runs the script on a fresh `SimFs`; returns the store, open.
pub fn run_script(lean: bool) -> Store {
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
    s
}

/// The script with `lean_pages` false keeps every sequence number.
pub fn engine_identity_with_lean_off() {
    let s = run_script(false);
    let ts = s.tables();
    assert!(
        ts.iter().all(|t| t.level == ts[0].level),
        "the script leaves one level: {:?}",
        ts.iter().map(|t| t.level).collect::<Vec<_>>()
    );
    assert!(ts.len() >= 2, "test bug: {} bottom tables", ts.len());
    assert_none_zero(&ts, "lean off");
    let oldest = s.m.last;
    assert_bottom(
        &all_entries(&ts),
        &expected_bottom(&s.m, oldest, false),
        "lean off",
    );
    s.check_reads(&[], &[key(999)], "lean off");
}

/// With `lean_pages` true the same script zeroes them, so the test above can fail.
pub fn engine_lean_on_differs() {
    let s = run_script(true);
    assert_all_zero(&s.tables(), "lean on");
    s.check_reads(&[], &[key(999)], "lean on");
}
