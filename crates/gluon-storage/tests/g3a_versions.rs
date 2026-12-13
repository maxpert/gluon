//! Slice 038 (G3a), acceptance 2: T-F1 (design 03 §1.5, DUR-6). One user
//! key with 10^6 versions is written and read back: the table only grows
//! (page counts are `u32`, byte counters `u64`), every version reads back
//! through the iterator, and `get` finds the right version at snapshots
//! across the whole run, through the fence, tree descent and `CONT_NEXT`.
//!
//! Also the named test of the `MissingContNext` canary
//! (`named::many_versions_iterator_differential`).
//!
//! `GLUON_G3A_TF1_VERSIONS` overrides the 10^6 (for a quick local loop).

mod g1_util;
mod g2_util;
mod g3a_util;

use std::path::Path;
use std::sync::Arc;

use g3a_util::*;

const KEY: &[u8] = b"t-f1/the-one-key";

/// The value of version `s`: its seq, little-endian (8 bytes, inline at
/// `C` = 512, a `RunValue` at `C` = 0).
fn value_of(s: Seq) -> [u8; 8] {
    s.to_le_bytes()
}

#[test]
fn t_f1_a_million_versions_of_one_key() {
    let n = env_count("GLUON_G3A_TF1_VERSIONS", 1_000_000);
    for c in [512usize, 0] {
        let ctx = format!("T-F1 {n} versions, C = {c}");
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        fs.create_dir_all(Path::new(DIR)).unwrap();
        let path = table_path(&ID);
        let sink = FileSink::create(&fs, &path).expect("FileSink::create");
        let o = topts_co(c, 0);
        let mut b = Table2Builder::new(sink, o, ID).expect("Table2Builder::new");
        // A key before and a key after the long run.
        b.add(b"t-a", 5, Kind::Value, b"before").unwrap();
        for s in (1..=n).rev() {
            let v = value_of(10 + s);
            b.add(KEY, 10 + s, Kind::Value, &v)
                .unwrap_or_else(|e| panic!("{ctx}: add version {s}: {e}"));
        }
        b.add(b"t-z", 7, Kind::Value, b"after").unwrap();
        let (_, meta) = b.finish().unwrap_or_else(|e| panic!("{ctx}: finish: {e}"));
        let f = &meta.footer;
        assert_eq!(f.entries, n + 2, "{ctx}: entries");
        assert_eq!(f.distinct_keys, 3, "{ctx}: distinct_keys");
        assert_eq!((f.min_seq, f.max_seq), (5, 10 + n), "{ctx}: seqs");
        assert_eq!(
            f.raw_value_bytes,
            8 * n + 6 + 5,
            "{ctx}: raw_value_bytes (u64)"
        );
        assert!(
            u64::from(f.key_pages) >= n / 256,
            "{ctx}: {} key pages for {n} entries",
            f.key_pages
        );
        assert!(f.index_levels >= 1, "{ctx}: index levels");

        let t =
            Table2::open(&fs, &path, meta.pages, ID).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        assert_eq!(t.footer(), f, "{ctx}: opened footer");

        // Every version through the iterator, without holding them.
        let mut it = t.iter();
        let first = it.next().unwrap().expect("t-a");
        assert_eq!(
            (first.key, first.seq, first.value),
            (&b"t-a"[..], 5, &b"before"[..])
        );
        for s in (1..=n).rev() {
            let e = it
                .next()
                .unwrap_or_else(|e| panic!("{ctx}: next at version {s}: {e}"))
                .unwrap_or_else(|| panic!("{ctx}: the iterator ended at version {s}"));
            assert!(
                e.key == KEY && e.seq == 10 + s && e.value == value_of(10 + s),
                "{ctx}: version {s}: got seq {} ({} B)",
                e.seq,
                e.value.len()
            );
        }
        let last = it.next().unwrap().expect("t-z");
        assert_eq!((last.key, last.seq), (&b"t-z"[..], 7));
        assert!(it.next().unwrap().is_none(), "{ctx}: past the end");

        // Point reads across the run of versions.
        let mut cache = PageCache::new();
        let mut snaps = vec![
            MAX_SEQ,
            10 + n,
            9 + n,
            10 + n / 2,
            11 + n / 3,
            12,
            11,
            10,
            9,
            0,
        ];
        let mut rng = SimRng::new(n);
        snaps.extend((0..64).map(|_| 11 + rng.below(n)));
        for s in snaps {
            let got = get_owned(&t, KEY, s, &mut cache)
                .unwrap_or_else(|e| panic!("{ctx}: get at {s}: {e}"));
            let want = (s >= 11).then(|| {
                let v = s.min(10 + n);
                (v, Kind::Value, value_of(v).to_vec())
            });
            assert_eq!(got, want, "{ctx}: get at {s}");
            let d = t
                .descend(KEY, s)
                .unwrap_or_else(|e| panic!("{ctx}: descend at {s}: {e}"));
            assert_eq!(
                d.map(|r| (r.page, r.run, r.front)),
                t.fence_get(KEY, s).map(|g| (g.page, g.run, g.front)),
                "{ctx}: descend at {s} against the fence"
            );
        }
        assert_eq!(
            get_owned(&t, b"t-z", MAX_SEQ, &mut cache).unwrap(),
            Some((7, Kind::Value, b"after".to_vec()))
        );
    }
}

#[test]
fn many_versions_iterator_differential() {
    named::many_versions_iterator_differential();
}
