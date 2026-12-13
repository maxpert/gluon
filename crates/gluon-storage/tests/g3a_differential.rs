//! Slice 038 (G3a), acceptance 1: table v2 against a model, through `get`
//! and the iterator, at every SIMD level this CPU supports, with `C` in
//! {0, 512, 2,048} and `O` in {0, `C`}; byte identity across levels and
//! with the spec's reference writer (`g3a_util::reference`).
//!
//! Also: the fence and tree descent against first principles, `MemSink`
//! and `FileSink` give the same bytes, the builder's argument checks, index
//! page cuts under every `tie_min_fill`, a deep index, and
//! `KeyPageView::entry_into` against `entry`.
//!
//! Seeds: `GLUON_G3A_SEEDS` (default 2) or `GLUON_G3A_SEED`.

mod g1_util;
mod g2_util;
mod g3a_util;

use g3a_util::*;

/// The models of one seed at `(c, o)`: random keys of each shape (with
/// large values), the edge keys with §1.9's lengths, 300 versions of one
/// key, and the run edges (a 64-page group, values ending on run-page
/// boundaries).
fn corpus(seed: u64, c: usize, o: usize) -> Vec<(String, Model)> {
    let mut out = Vec::new();
    for shape in SHAPES {
        out.push((
            format!("random {shape:?}"),
            random_model(seed * 31 + c as u64 + o as u64, shape, 150, c, o, true),
        ));
    }
    out.push(("edge keys".into(), g2_util::edge_model(c, o)));
    out.push(("300 versions".into(), g2_util::versions_model(seed)));
    for (name, m) in g2_util::run_edge_models() {
        out.push((name, m));
    }
    out
}

/// Builds `m` at every level: each equals the reference table, opens, and
/// reads back as the model.
fn differential(m: &Model, o: &Table2Options, ctx: &str, rng: &mut SimRng) {
    let want = ref_table(m, o, ID, 1);
    for k in levels() {
        let ctx = format!("{ctx}: level {}", k.level());
        let (pages, meta) = build_pages(m, o, ID, k, &ctx);
        assert_table_eq(&pages, &want, &ctx);
        assert_eq!(meta.pages, want.n_pages(), "{ctx}: meta.pages");
        assert_eq!(meta.footer, want.footer, "{ctx}: meta.footer");
        assert_eq!(meta.identity, ID, "{ctx}: meta.identity");
        let t = open_ok(&pages, ID, k, &ctx);
        assert_eq!(t.footer(), &want.footer, "{ctx}: the opened footer");
        check_table(&t, m, &o.groups, &ctx, rng);
    }
}

#[test]
fn differential_every_level_every_cutoff() {
    for seed in g3a_seeds(2) {
        let mut rng = SimRng::new(0x0038_D1FF ^ seed);
        for (c, o) in CO_PAIRS {
            for (name, m) in corpus(seed, c, o) {
                let ctx = format!("seed {seed}: {name}: (C, O) = ({c}, {o})");
                differential(&m, &topts_co(c, o), &ctx, &mut rng);
            }
        }
    }
}

#[test]
fn differential_index_cuts_under_every_tie_min_fill() {
    // Shape 3 at 16 keys per entity over 1,200 entities: hundreds of key
    // pages, so index level 0 spans several pages whose separators share
    // long prefixes, and the index tie rule (§1.4, "Index pages follow the
    // same rule with the same minimum fill") decides some cuts.
    let m = entity_model(16, 1200, 100);
    let mut rng = SimRng::new(0x7135);
    for tie in [0u8, 50, 75, 100] {
        let o = topts(cfg(0, 0, tie, 128, 2));
        let want = ref_table(&m, &o, ID, 1);
        assert!(
            want.levels[0].len() >= 2,
            "test bug: tie {tie}: one level 0 page"
        );
        differential(&m, &o, &format!("entities tie {tie}"), &mut rng);
    }
}

#[test]
fn differential_deep_index() {
    let m = named::deep_model();
    let o = topts_co(0, 0);
    let want = ref_table(&m, &o, ID, 1);
    assert!(
        want.levels.len() >= 3,
        "test bug: {} index levels",
        want.levels.len()
    );
    differential(&m, &o, "deep index", &mut SimRng::new(0xDEE9));
}

#[test]
fn differential_single_entry_and_single_key_page() {
    let mut rng = SimRng::new(1);
    for (c, o) in CO_PAIRS {
        let mut one = Model::default();
        one.put(b"only", 7, Kind::Value, b"v");
        differential(
            &one,
            &topts_co(c, o),
            &format!("one entry ({c}, {o})"),
            &mut rng,
        );
        let mut tomb = Model::default();
        tomb.put(&[0xFF; 1024], 9, Kind::Tombstone, &[]);
        differential(
            &tomb,
            &topts_co(c, o),
            &format!("one tombstone ({c}, {o})"),
            &mut rng,
        );
        let mut empty_key = Model::default();
        empty_key.put(b"", 3, Kind::Value, &[]);
        empty_key.put(b"", 2, Kind::Value, b"older");
        differential(
            &empty_key,
            &topts_co(c, o),
            &format!("empty key ({c}, {o})"),
            &mut rng,
        );
    }
}

#[test]
fn differential_filter_densities() {
    // 0, 1 and 100 bits per key: one block, and several filter pages.
    let m = random_model(5, Shape::Random16, 600, 0, 0, false);
    let mut rng = SimRng::new(5);
    for mb in [0u32, 1_000, 100_000] {
        let o = Table2Options {
            groups: cfg_co(0, 0),
            filter_millibits_per_key: mb,
        };
        let want = ref_table(&m, &o, ID, 1);
        if mb == 100_000 {
            assert!(
                want.footer.filter_pages_per_plane >= 2,
                "test bug: one filter page"
            );
        }
        differential(&m, &o, &format!("filter {mb} millibits"), &mut rng);
    }
}

#[test]
fn file_sink_writes_the_mem_sink_bytes() {
    let m = random_model(3, Shape::TenantEntityId, 300, 512, 0, true);
    let o = topts_co(512, 0);
    let (pages, meta) = build_pages(&m, &o, ID, scalar(), "mem sink");
    let fs: std::sync::Arc<dyn Fs> = std::sync::Arc::new(SimFs::new());
    fs.create_dir_all(std::path::Path::new(DIR)).unwrap();
    let path = table_path(&ID);
    let sink = FileSink::create(&fs, &path).expect("FileSink::create");
    let mut b = Table2Builder::new(sink, o, ID).expect("Table2Builder::new");
    for e in m.entries() {
        b.add(&e.key, e.seq, e.kind, &e.value).expect("add");
    }
    let (_sink, fmeta) = b.finish().expect("finish");
    assert_eq!(fmeta, meta, "file sink: meta");
    let bytes = fs.read_all(&path).expect("read the table file");
    assert_eq!(bytes.len(), pages.len() * PAGE_SIZE, "file sink: length");
    assert!(
        bytes == pages.as_flattened(),
        "file sink: bytes differ from the memory sink's"
    );
    // A second FileSink on the same path is refused (files are never
    // reused), and nothing is overwritten.
    assert!(FileSink::create(&fs, &path).is_err(), "create over a table");
    assert!(fs.read_all(&path).unwrap() == bytes);
}

#[test]
fn builder_argument_checks() {
    // Options out of range.
    for bad in [
        cfg(2049, 0, 75, 128, 2),
        cfg(512, 513, 75, 128, 2),
        cfg(0, 0, 101, 128, 2),
    ] {
        let r = Table2Builder::new(MemSink::default(), topts(bad), ID);
        assert!(is_invalid_argument(&r.map(|_| ())), "{bad:?}");
    }
    // No entries.
    let b = Table2Builder::new(MemSink::default(), topts_co(0, 0), ID).unwrap();
    assert!(
        is_invalid_argument(&b.finish().map(|_| ())),
        "finish with no entries"
    );
    // Rejected adds leave the builder unchanged: the bytes equal a clean
    // build of the accepted entries.
    let m = random_model(11, Shape::Sequential, 200, 0, 0, false);
    let o = topts_co(0, 0);
    let (want, _) = build_pages(&m, &o, ID, scalar(), "clean");
    let mut b = Table2Builder::new(MemSink::default(), o, ID).unwrap();
    let es = m.entries();
    for (i, e) in es.iter().enumerate() {
        b.add(&e.key, e.seq, e.kind, &e.value).unwrap();
        if i == 50 {
            for (k, s, kind, v) in [
                (es[10].key.clone(), es[10].seq, Kind::Value, vec![]),
                (e.key.clone(), e.seq, Kind::Value, vec![]),
                (vec![0xAB; 1025], 1, Kind::Value, vec![]),
                (vec![0xFF; 8], 1, Kind::Tombstone, vec![1]),
                (vec![0xFF; 8], MAX_SEQ + 1, Kind::Value, vec![]),
            ] {
                let r = b.add(&k, s, kind, &v);
                assert!(is_invalid_argument(&r), "a bad add at entry {i}");
            }
        }
    }
    let (sink, _) = b.finish().unwrap();
    assert!(sink.pages == want, "rejected adds changed the bytes");
}

#[test]
fn entry_into_equals_entry_and_reuses_its_buffer() {
    let m = g2_util::edge_model(512, 0);
    let o = topts_co(512, 0);
    let (pages, _) = build_pages(&m, &o, ID, scalar(), "entry_into");
    for k in levels() {
        let t = open_ok(&pages, ID, k, "entry_into");
        let ctx = t.context();
        let mut out = PageEntry {
            key: Vec::with_capacity(1024),
            seq: 0,
            kind: ValueKind::Inline,
            same_key: false,
            value: ValueLoc::None,
        };
        for ord in 0..t.footer().key_pages {
            let g = t.group(ord).expect("group");
            let page = &pages[g.page as usize];
            let v = KeyPageView::parse_with_kernels(page, g.page, &ctx, k)
                .unwrap_or_else(|e| panic!("level {}: page {}: {e}", k.level(), g.page));
            for i in 0..v.len() {
                let want = v.entry(i);
                v.entry_into(i, &mut out);
                assert_eq!(out, want, "level {}: page {} entry {i}", k.level(), g.page);
                assert!(out.key.capacity() >= 1024, "entry_into dropped the buffer");
            }
        }
    }
}
