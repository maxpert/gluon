//! Digests of written bytes, pinned as constants in the test that checks
//! them. `GLUON_BLESS=1` puts what the test computed into its own source,
//! instead of comparing; the change is then committed with the change of the
//! format that caused it.

#![allow(dead_code)]

use std::path::Path;

/// Whether `GLUON_BLESS=1`.
pub fn blessing() -> bool {
    std::env::var("GLUON_BLESS").is_ok_and(|v| v == "1")
}

fn hex(v: u64) -> String {
    let h = format!("{v:016x}");
    format!("0x{}_{}_{}_{}", &h[..4], &h[4..8], &h[8..12], &h[12..])
}

/// Replaces the value of `const name: ty = ..;` in `tests/{file}`.
fn put(file: &str, name: &str, ty: &str, value: &str) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join(file);
    let src = std::fs::read_to_string(&path).expect("read the test's source");
    let head = format!("\nconst {name}: {ty} = ");
    let parts: Vec<&str> = src.split(&head).collect();
    let [before, after] = parts[..] else {
        panic!("{file}: want one `const {name}: {ty}`");
    };
    let end = after.find(';').expect("a `;`");
    let new = format!("{before}{head}{value}{}", &after[end..]);
    std::fs::write(&path, new).expect("write the test's source");
    println!("{file}: {name} = {value}");
}

/// `got` equals the constant `name` of `tests/{file}`, whose value is
/// `want`.
#[track_caller]
pub fn digest(file: &str, name: &str, want: u64, got: u64) {
    if blessing() {
        put(file, name, "u64", &hex(got));
    } else {
        assert_eq!(hex(got), hex(want), "{file}: {name}");
    }
}

/// [`digest`] for a constant of two digests. Returns the mismatch.
pub fn digests(file: &str, name: &str, want: [u64; 2], got: [u64; 2]) -> Option<String> {
    let text = |d: [u64; 2]| format!("[{}, {}]", hex(d[0]), hex(d[1]));
    if blessing() {
        put(file, name, "[u64; 2]", &text(got));
        return None;
    }
    (got != want).then(|| format!("{name}: got {}, want {}", text(got), text(want)))
}
