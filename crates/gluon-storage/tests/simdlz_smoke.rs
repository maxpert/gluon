//! The vendored simdlz `4526098`: its public API, its memory constants and its
//! package.
//!
//! - one 4 KiB block with a 64 KiB (65,535 B) dictionary round-trips with
//!   identical bytes on every available `Isa`, through the public API only
//!   (`Compressor::with_isa`, `DictDecompressor::with_isa`);
//! - `memory_bytes()` after `reserve(65_536)` is pinned for `Compressor`,
//!   `DictDecompressor` (with a 65,535 B dictionary and with none) and
//!   `EncoderDict` (which has no `reserve`: pinned at 65,535 B), plus
//!   `Decompressor`;
//! - `vendor/simdlz/REVISION` is `4526098` and the package came from that
//!   commit (`.cargo_vcs_info.json`);
//! - no C build: the lock file closure of `simdlz` is `simdlz` and
//!   `xxhash-rust` only, the vendored manifest has `build = false` and no
//!   `links`, and the vendored tree holds no C source or build script;
//! - goldens pinned to the vendored revision: the encoder's bytes for the
//!   4 KiB block, the trainer's dictionary, and the vendored tree itself
//!   (any edit to a vendored file fails here).
//!
//! ```sh
//! cargo test -p gluon-storage --release --test simdlz_smoke
//! ```

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use gluon_storage::fs::SimRng;
use simdlz::{
    Compressor, Decompressor, Dict, DictDecompressor, EncoderDict, Error, Isa, MAX_BLOCK_SIZE,
    MAX_BLOCK_SIZE_WITH_DICT, MAX_DICT_SIZE,
};
use xxhash_rust::xxh3::xxh3_64;

const REVISION_SHORT: &str = "4526098";
const REVISION_FULL: &str = "452609828c9efa9fae195db947c23dd01ecad38c";

/// Every level simdlz names; the ones this CPU runs are tested.
const ALL_ISAS: [Isa; 4] = [Isa::Scalar, Isa::Neon, Isa::Sse42, Isa::Avx2];

fn isas() -> Vec<Isa> {
    let v: Vec<Isa> = ALL_ISAS.into_iter().filter(|i| i.is_available()).collect();
    assert!(v.contains(&Isa::Scalar), "scalar is always available");
    v
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn vendor_dir() -> PathBuf {
    repo_root().join("vendor/simdlz")
}

const WORDS: [&str; 24] = [
    "the", "key", "value", "page", "table", "group", "run", "level", "flush", "compact", "merge",
    "cache", "read", "write", "block", "sequence", "snapshot", "manifest", "budget", "filter",
    "index", "region", "stream", "verify",
];

/// Text-like bytes: JSON-ish records over a small vocabulary, so a
/// dictionary trained or cut from the same generator pays off.
fn text(rng: &mut SimRng, n: usize) -> Vec<u8> {
    let mut v = Vec::with_capacity(n + 64);
    while v.len() < n {
        let id = rng.below(100_000);
        let a = WORDS[rng.below(WORDS.len() as u64) as usize];
        let b = WORDS[rng.below(WORDS.len() as u64) as usize];
        let c = WORDS[rng.below(WORDS.len() as u64) as usize];
        let rec = format!(
            "{{\"id\":{id},\"name\":\"{a} {b}\",\"tags\":[\"{c}\",\"{a}\"],\"ok\":{}}}\n",
            rng.below(2) == 1
        );
        v.extend_from_slice(rec.as_bytes());
    }
    v.truncate(n);
    v
}

/// The fixed 65,535 B dictionary and 4 KiB block of the round-trip test.
fn dict_and_block() -> (Vec<u8>, Vec<u8>) {
    let mut rng = SimRng::new(0xC1_D1C7);
    let dict = text(&mut rng, MAX_DICT_SIZE);
    let block = text(&mut rng, 4096);
    (dict, block)
}

/// Golden: XXH3-64 of the encoder's block for `dict_and_block()` (the same on
/// every level), pinned to the vendored revision. Regenerated only when the
/// vendored simdlz is updated.
const GOLDEN_BLOCK_XXH3: u64 = 0xd630_f6a5_8046_d40b;
/// Golden: XXH3-64 of the trained dictionary of `train_samples()`.
const GOLDEN_TRAINED_XXH3: u64 = 0x01b2_a24d_8650_a533;
/// Golden: the vendored tree (every file but `REVISION`; see `tree_hash`).
const GOLDEN_VENDOR_TREE_XXH3: u64 = 0x98a6_14db_7ca0_145f;

#[test]
fn block_4k_dict_64k_roundtrips_identically_on_every_isa() {
    let (dict_bytes, block) = dict_and_block();
    assert_eq!(dict_bytes.len(), 65_535);
    assert_eq!(block.len(), 4096);
    let enc = EncoderDict::new(&dict_bytes).expect("EncoderDict::new(65,535 B)");
    let dict = Dict::new(&dict_bytes).expect("Dict::new(65,535 B)");
    assert_eq!(enc.as_bytes(), &dict_bytes[..]);

    let mut by_isa: Vec<(Isa, Vec<u8>)> = Vec::new();
    for isa in isas() {
        let mut c = Compressor::with_isa(isa).expect("with_isa on an available level");
        assert_eq!(c.isa(), isa);
        c.reserve(65_536).unwrap();
        let mut out = vec![0xAB; 3]; // append never clears
        let n = c
            .compress_block_append(&block, Some(&enc), &mut out)
            .unwrap_or_else(|e| panic!("{}: compress: {e}", isa.name()));
        assert_eq!(&out[..3], &[0xAB; 3], "{}: append cleared", isa.name());
        assert_eq!(out.len(), 3 + n, "{}", isa.name());
        let blk = out[3..].to_vec();
        assert!(
            blk.len() < block.len() / 2,
            "{}: a 4 KiB block of the dictionary's text stored in {} B",
            isa.name(),
            blk.len()
        );
        // compress_block_into gives the same bytes.
        let mut dst = vec![0u8; simdlz::compressed_buffer_len(block.len())];
        let m = c.compress_block_into(&block, Some(&enc), &mut dst).unwrap();
        assert_eq!(&dst[..m], &blk[..], "{}: into != append", isa.name());
        by_isa.push((isa, blk));
    }
    let scalar = by_isa[0].1.clone();
    for (isa, b) in &by_isa {
        assert_eq!(b, &scalar, "{}: bytes differ from scalar's", isa.name());
    }
    // Every level decodes every level's block (they are the same bytes, so
    // this is every decoder on the one block), by both entries.
    for isa in isas() {
        let mut d = DictDecompressor::with_isa(&dict, isa).unwrap();
        assert_eq!(d.isa(), isa);
        d.reserve(65_536).unwrap();
        let mut dst = vec![0u8; block.len()];
        let n = d
            .decompress_block_into(&scalar, block.len(), &mut dst)
            .unwrap();
        assert_eq!(n, block.len());
        assert_eq!(dst, block, "{}: decompress_block_into", isa.name());
        let r = d.decompress_block_ref(&scalar, block.len()).unwrap();
        assert_eq!(r, &block[..], "{}: decompress_block_ref", isa.name());
        // Any other raw_len is an error, never a panic.
        for bad in [block.len() - 1, block.len() + 1] {
            assert!(
                d.decompress_block_ref(&scalar, bad).is_err(),
                "{}: raw_len {bad} accepted",
                isa.name()
            );
        }
    }
    let got = xxh3_64(&scalar);
    assert_eq!(
        got,
        GOLDEN_BLOCK_XXH3,
        "golden encoder block changed: got {got:#018x} ({} B)",
        scalar.len()
    );
}

#[test]
fn unavailable_isa_is_an_error() {
    let (dict_bytes, _) = dict_and_block();
    let dict = Dict::new(&dict_bytes).unwrap();
    for isa in ALL_ISAS.into_iter().filter(|i| !i.is_available()) {
        assert_eq!(
            Compressor::with_isa(isa).err(),
            Some(Error::IsaUnavailable(isa))
        );
        assert_eq!(
            Decompressor::with_isa(isa).err(),
            Some(Error::IsaUnavailable(isa))
        );
        assert_eq!(
            DictDecompressor::with_isa(&dict, isa).err(),
            Some(Error::IsaUnavailable(isa))
        );
    }
}

#[test]
fn no_dictionary_roundtrips_identically_on_every_isa() {
    let (_, block) = dict_and_block();
    let empty = Dict::new(&[]).unwrap();
    let mut first: Option<Vec<u8>> = None;
    for isa in isas() {
        let mut c = Compressor::with_isa(isa).unwrap();
        let mut blk = Vec::new();
        c.compress_block_append(&block, None, &mut blk).unwrap();
        match &first {
            None => first = Some(blk.clone()),
            Some(f) => assert_eq!(&blk, f, "{}: bytes differ", isa.name()),
        }
        for disa in isas() {
            // Slot 0 through Dict::new(&[]) and through Decompressor.
            let mut d = DictDecompressor::with_isa(&empty, disa).unwrap();
            assert_eq!(
                d.decompress_block_ref(&blk, block.len()).unwrap(),
                &block[..]
            );
            let mut p = Decompressor::with_isa(disa).unwrap();
            let mut out = Vec::new();
            p.decompress_block_append(&blk, block.len(), &mut out)
                .unwrap();
            assert_eq!(out, block);
        }
    }
}

const RESERVE: usize = 65_536;

/// The pinned constants: every context calls `reserve(65_536)` at creation,
/// and `memory_bytes()` is then what the engine charges for it; a
/// `Compressor` grows once more, at its first block with a dictionary (a larger
/// table; it copies no dictionary). Measured on simdlz
/// `4526098`.
const COMPRESSOR_BYTES: usize = 106_528;
const COMPRESSOR_DICT_64K_BYTES: usize = 122_912;
const DICT_DECOMPRESSOR_64K_BYTES: usize = 131_391;
const DICT_DECOMPRESSOR_EMPTY_BYTES: usize = 65_856;
const DECOMPRESSOR_BYTES: usize = 4_288;
const ENCODER_DICT_64K_BYTES: usize = 114_735;

#[test]
fn memory_bytes_after_reserve_are_pinned() {
    let (dict_bytes, block) = dict_and_block();
    let dict = Dict::new(&dict_bytes).unwrap();
    let empty = Dict::new(&[]).unwrap();
    let enc = EncoderDict::new(&dict_bytes).unwrap();
    assert_eq!(
        enc.memory_bytes(),
        ENCODER_DICT_64K_BYTES,
        "EncoderDict(65,535 B)"
    );
    let big: Vec<u8> = {
        let mut rng = SimRng::new(7);
        text(&mut rng, MAX_BLOCK_SIZE_WITH_DICT)
    };
    for isa in isas() {
        let name = isa.name();
        let mut c = Compressor::with_isa(isa).unwrap();
        c.reserve(RESERVE).unwrap();
        assert_eq!(c.memory_bytes(), COMPRESSOR_BYTES, "{name}: Compressor");
        let mut d = DictDecompressor::with_isa(&dict, isa).unwrap();
        d.reserve(RESERVE).unwrap();
        assert_eq!(
            d.memory_bytes(),
            DICT_DECOMPRESSOR_64K_BYTES,
            "{name}: DictDecompressor(65,535 B)"
        );
        let mut e = DictDecompressor::with_isa(&empty, isa).unwrap();
        e.reserve(RESERVE).unwrap();
        assert_eq!(
            e.memory_bytes(),
            DICT_DECOMPRESSOR_EMPTY_BYTES,
            "{name}: DictDecompressor(empty)"
        );
        let mut p = Decompressor::with_isa(isa).unwrap();
        p.reserve(RESERVE).unwrap();
        assert_eq!(p.memory_bytes(), DECOMPRESSOR_BYTES, "{name}: Decompressor");

        // Work within the reserve does not move the constants.
        for v in [&block[..], &big[..]] {
            let mut out0 = Vec::new();
            c.compress_block_append(v, None, &mut out0).unwrap();
        }
        assert_eq!(
            c.memory_bytes(),
            COMPRESSOR_BYTES,
            "{name}: Compressor grew"
        );
        for v in [&block[..], &big[..]] {
            let mut out = Vec::new();
            c.compress_block_append(v, Some(&enc), &mut out).unwrap();
            assert_eq!(d.decompress_block_ref(&out, v.len()).unwrap(), v);
            let mut out0 = Vec::new();
            c.compress_block_append(v, None, &mut out0).unwrap();
            assert_eq!(e.decompress_block_ref(&out0, v.len()).unwrap(), v);
            let mut dec = Vec::new();
            p.decompress_block_append(&out0, v.len(), &mut dec).unwrap();
            assert_eq!(dec, v);
            assert_eq!(
                c.memory_bytes(),
                COMPRESSOR_DICT_64K_BYTES,
                "{name}: Compressor(65,535 B)"
            );
        }
        assert_eq!(
            d.memory_bytes(),
            DICT_DECOMPRESSOR_64K_BYTES,
            "{name}: grew"
        );
        assert_eq!(
            e.memory_bytes(),
            DICT_DECOMPRESSOR_EMPTY_BYTES,
            "{name}: grew"
        );
        assert_eq!(p.memory_bytes(), DECOMPRESSOR_BYTES, "{name}: grew");
        // A rebind to a dictionary of the same size does not move it.
        let other = Dict::new(&big[..MAX_DICT_SIZE]).unwrap();
        d.rebind(&other);
        assert_eq!(
            d.memory_bytes(),
            DICT_DECOMPRESSOR_64K_BYTES,
            "{name}: rebind"
        );
        // Past the reserve is an error, not growth.
        assert_eq!(c.reserve(MAX_BLOCK_SIZE + 1), Err(Error::InputTooLarge));
        assert_eq!(d.reserve(RESERVE + 1), Err(Error::InputTooLarge));
    }
}

/// Samples for the trainer: 300 KiB of 1,536 B text values.
fn train_samples() -> Vec<Vec<u8>> {
    let mut rng = SimRng::new(0x7EA1);
    (0..200).map(|_| text(&mut rng, 1536)).collect()
}

#[test]
fn trainer_is_deterministic_and_pinned() {
    let samples = train_samples();
    let refs: Vec<&[u8]> = samples.iter().map(|v| v.as_slice()).collect();
    let a = simdlz::train_encoder_dictionary(&refs, MAX_DICT_SIZE).unwrap();
    let b = simdlz::train_encoder_dictionary(&refs, MAX_DICT_SIZE).unwrap();
    assert_eq!(a.as_bytes(), b.as_bytes(), "the trainer is deterministic");
    assert!(!a.as_bytes().is_empty() && a.as_bytes().len() <= MAX_DICT_SIZE);
    assert_eq!(
        a.memory_bytes(),
        a.as_bytes().len() + 49_200,
        "EncoderDict: the dictionary and its index"
    );
    // The two encodes of one value with the two (identical) dictionaries
    // are identical on every level.
    let mut rng = SimRng::new(99);
    let v = text(&mut rng, 1536);
    let mut first: Option<Vec<u8>> = None;
    for isa in isas() {
        for d in [&a, &b] {
            let mut out = Vec::new();
            Compressor::with_isa(isa)
                .unwrap()
                .compress_block_append(&v, Some(d), &mut out)
                .unwrap();
            match &first {
                None => first = Some(out),
                Some(f) => assert_eq!(&out, f, "{}", isa.name()),
            }
        }
    }
    let got = xxh3_64(a.as_bytes());
    assert_eq!(
        got,
        GOLDEN_TRAINED_XXH3,
        "golden trained dictionary changed: got {got:#018x} ({} B)",
        a.as_bytes().len()
    );
}

#[test]
fn revision_file_names_the_commit() {
    let rev =
        std::fs::read_to_string(vendor_dir().join("REVISION")).expect("vendor/simdlz/REVISION");
    let lines: Vec<&str> = rev
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert_eq!(
        lines.first().copied(),
        Some(REVISION_SHORT),
        "REVISION: {rev:?}"
    );
    assert!(
        lines.contains(&REVISION_FULL),
        "REVISION must carry the full hash {REVISION_FULL}: {rev:?}"
    );
    assert!(REVISION_FULL.starts_with(REVISION_SHORT));
    // The package came from that commit.
    let vcs = std::fs::read_to_string(vendor_dir().join(".cargo_vcs_info.json"))
        .expect("vendor/simdlz/.cargo_vcs_info.json (cargo package output)");
    assert!(
        vcs.contains(&format!("\"sha1\": \"{REVISION_FULL}\"")),
        ".cargo_vcs_info.json names another commit: {vcs}"
    );
    assert!(!vcs.contains("dirty"), "packaged from a dirty tree: {vcs}");
}

/// `[[package]]` name → its `dependencies` names, from a `Cargo.lock`.
fn lock_graph(lock: &str) -> BTreeMap<String, Vec<String>> {
    let mut g: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for pkg in lock.split("[[package]]").skip(1) {
        let mut name = None;
        let mut deps = Vec::new();
        let mut in_deps = false;
        for line in pkg.lines() {
            let l = line.trim();
            if let Some(n) = l.strip_prefix("name = ") {
                name = Some(n.trim_matches('"').to_string());
            } else if l.starts_with("dependencies = [") {
                in_deps = !l.ends_with(']');
            } else if in_deps {
                if l == "]" {
                    in_deps = false;
                } else {
                    // "name" or "name version" or "name version (source)".
                    let d = l.trim_end_matches(',').trim_matches('"');
                    deps.push(d.split(' ').next().unwrap().to_string());
                }
            }
        }
        let name = name.expect("[[package]] without a name");
        g.entry(name).or_default().extend(deps);
    }
    g
}

#[test]
fn no_c_build() {
    let lock = std::fs::read_to_string(repo_root().join("Cargo.lock")).unwrap();
    let g = lock_graph(&lock);
    assert!(
        g.get("gluon-storage")
            .is_some_and(|d| d.iter().any(|x| x == "simdlz")),
        "gluon-storage must depend on simdlz in Cargo.lock"
    );
    // The closure of simdlz in the lock file.
    let mut seen = BTreeSet::new();
    let mut todo = vec!["simdlz".to_string()];
    while let Some(p) = todo.pop() {
        if seen.insert(p.clone()) {
            for d in g.get(&p).unwrap_or_else(|| panic!("{p} not in Cargo.lock")) {
                todo.push(d.clone());
            }
        }
    }
    let want: BTreeSet<String> = ["simdlz", "xxhash-rust"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    assert_eq!(
        seen, want,
        "simdlz's dependency closure (one transitive dependency)"
    );
    // simdlz is the vendored path package (no registry source).
    let simdlz_entry = lock
        .split("[[package]]")
        .find(|p| p.contains("name = \"simdlz\""))
        .unwrap();
    assert!(
        !simdlz_entry.contains("source ="),
        "simdlz must be the vendored path package"
    );

    // The vendored manifest: no build script, no native library.
    let manifest = std::fs::read_to_string(vendor_dir().join("Cargo.toml")).unwrap();
    assert!(
        manifest.contains("build = false"),
        "vendored manifest: build = false"
    );
    assert!(
        !manifest.contains("links"),
        "vendored manifest names a native library"
    );
    assert!(
        !manifest.contains("build-dependencies"),
        "vendored manifest has build deps"
    );
    assert!(manifest.contains("rust-version = \"1.95\""));
    // No C sources or build script in the vendored tree.
    for (rel, _) in vendor_files() {
        let ext = Path::new(&rel)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("");
        assert!(
            !matches!(ext, "c" | "h" | "cc" | "cpp" | "S" | "s" | "asm"),
            "C or assembly source vendored: {rel}"
        );
        assert_ne!(rel, "build.rs", "build script vendored");
    }
}

#[test]
fn manifests_pin_msrv_exclude_and_dependency_line() {
    let ws = std::fs::read_to_string(repo_root().join("Cargo.toml")).unwrap();
    assert!(
        ws.contains("rust-version = \"1.95\""),
        "workspace rust-version 1.95"
    );
    assert!(
        ws.contains("exclude = [\"vendor/*\"]"),
        "workspace exclude = [\"vendor/*\"]"
    );
    let st =
        std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml")).unwrap();
    let lines: Vec<&str> = st
        .lines()
        .filter(|l| l.trim_start().starts_with("simdlz"))
        .collect();
    assert_eq!(
        lines,
        vec!["simdlz = { path = \"../../vendor/simdlz\" }"],
        "gluon-storage: exactly the path dependency, no features"
    );
}

/// Every file of the vendored tree but `REVISION` (and Finder's `.DS_Store`), by
/// relative path.
fn vendor_files() -> Vec<(String, Vec<u8>)> {
    fn walk(root: &Path, dir: &Path, out: &mut Vec<(String, Vec<u8>)>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let e = e.unwrap();
            let p = e.path();
            if p.is_dir() {
                walk(root, &p, out);
            } else {
                let rel = p
                    .strip_prefix(root)
                    .unwrap()
                    .to_string_lossy()
                    .replace('\\', "/");
                if rel != "REVISION" && !rel.ends_with(".DS_Store") {
                    out.push((rel, std::fs::read(&p).unwrap()));
                }
            }
        }
    }
    let root = vendor_dir();
    let mut v = Vec::new();
    walk(&root, &root, &mut v);
    v.sort();
    v
}

/// XXH3-64 over (path, 0, len as u64 LE, bytes) of every vendored file, in
/// path order.
fn tree_hash() -> (u64, usize) {
    let files = vendor_files();
    let mut buf = Vec::new();
    for (rel, bytes) in &files {
        buf.extend_from_slice(rel.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
        buf.extend_from_slice(bytes);
    }
    (xxh3_64(&buf), files.len())
}

#[test]
fn vendored_tree_is_unchanged() {
    let (got, n) = tree_hash();
    let names: Vec<String> = vendor_files().into_iter().map(|(r, _)| r).collect();
    for must in [
        "Cargo.toml",
        "Cargo.toml.orig",
        ".cargo_vcs_info.json",
        "src/lib.rs",
    ] {
        assert!(
            names.iter().any(|r| r == must),
            "{must} missing from vendor/simdlz"
        );
    }
    assert_eq!(
        got, GOLDEN_VENDOR_TREE_XXH3,
        "vendored tree changed: got {got:#018x} over {n} files; vendored files are never edited \
         (replace them only by a new revision)"
    );
}
