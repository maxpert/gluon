//! IL3's named test bodies, shared by `tests/ilv_builder_bytes.rs`,
//! `tests/ilv_builder.rs` and the canaries (`tests/ilv_canary.rs`).
//!
//! Every fixture uses the tie lever of [`super::gkey`] (`tie_min_fill` 0,
//! 16 keys per group) unless it says otherwise, so each key page is one
//! group and the layouts below are exact. Page numbers are logical pages.

use super::*;

/// The fixtures' numbers: `(C, O)` = (512, 0), tie 0, `S` 128, `R` 2.
pub fn lever(max_back: u32) -> RefCfg {
    RefCfg::new(0, max_back)
}

/// Builds `ins` with the reference, checks its golden, and runs the
/// reference reader and IL2's open checks on it. Returns the reference;
/// the caller checks the fixture's shape, then [`engine_matches`].
#[track_caller]
pub fn golden_case(name: &str, ins: &[In], rc: &RefCfg, golden: u64) -> RefIlv {
    let t = ref_ilv(ins, rc);
    check_golden(name, &t, golden);
    read_back(&t.pages, ins, rc.max_back, &format!("{name}: reference"));
    let _ = crate::ilv_map_util::open_ok(&t.pages, &format!("{name}: reference, IL2 open"));
    t
}

/// The engine's bytes (through whole runs and through one page per call)
/// equal the reference's.
#[track_caller]
pub fn engine_matches(name: &str, ins: &[In], rc: &RefCfg, t: &RefIlv) {
    let got = engine(ins, rc.table_options(), name);
    assert_same(&got, t, name);
    let one = engine_one_by_one(ins, rc.table_options(), name);
    assert_same(&one, t, &format!("{name}: one page per append"));
}

fn rec(t: &RefIlv, k: usize) -> &crate::ilv_map_util::Rec {
    &t.records[k]
}

fn tag(key: &[u8]) -> u8 {
    crate::ilv_page_util::tag_of(key)
}

// ───────────────────────────── goldens ─────────────────────────────

/// Values that end exactly on a page boundary (§I.2.4, m2: `x` names the
/// page the value fills).
///
/// ```text
/// K0 p0  1,024 + 3,072 B, head 0        range = page 1 exactly; x = 1 for both
/// K1 p2  5,000 B, head 0 (a boundary)   pages 3, 4; ends at 904
/// K2 p5  3,192 B, head 904, d 1         ends exactly at page 4's end: x = 0x80
/// K3 p6  700 B, head 0
/// ```
pub fn page_boundary(golden: u64) {
    let ins = groups(
        &[
            vec![(3, 1024), (9, 3072)],
            vec![(5, 5000)],
            vec![(2, 3192)],
            vec![(7, 700)],
        ],
        0x113_0001,
    );
    let t = golden_case("page_boundary", &ins, &lever(4), golden);
    use crate::ilv_map_util::Rec;
    assert_eq!(
        rec(&t, 0),
        &Rec::Listed {
            d: 0,
            pairs: vec![(tag(&gkey(0, 3)), 1), (tag(&gkey(0, 9)), 1)]
        },
        "fixture: K0's record"
    );
    assert_eq!(
        rec(&t, 2),
        &Rec::Listed {
            d: 1,
            pairs: vec![(tag(&gkey(2, 2)), 0x80)]
        },
        "fixture: K2 ends on its carried page's last byte"
    );
    assert_eq!(t.key_specs[3].head, 0, "fixture: K3 starts a fresh page");
    engine_matches("page_boundary", &ins, &lever(4), &t);
}

/// The `max_back` close at `m` (§I.2.2): a range continues a partial page
/// `m` pages back, and one `m + 1` back is closed.
///
/// ```text
/// K0       5,000 B: pages 1, 2; page 2 partial (904 B)
/// m − 1    inline-only key pages
/// Ka       1,000 B: head 904, d = m (q − c = m: no close); its close makes q − c = m + 1
/// Kc       5,000 B: head 0, two own pages, the last partial
/// m        inline-only key pages
/// Kb       1,000 B: head 0 (q − c = m + 1 at its open: closed)
/// ```
pub fn max_back_close(m: u32, golden: u64) {
    let mut spec = vec![vec![(0, 5000)]];
    spec.extend(inline_groups(m as usize - 1));
    let ka = spec.len();
    spec.push(vec![(0, 1000)]);
    let kc = spec.len();
    spec.push(vec![(0, 5000)]);
    spec.extend(inline_groups(m as usize));
    let kb = spec.len();
    spec.push(vec![(0, 1000)]);
    let ins = groups(&spec, 0x113_0002 + u64::from(m));
    let t = golden_case(&format!("max_back_close_{m}"), &ins, &lever(m), golden);
    let a = &t.key_specs[ka];
    assert_eq!(
        (a.head, a.page_no - a.base),
        (904, m),
        "fixture: Ka continues the partial page {m} back"
    );
    assert_eq!(t.key_specs[kc].head, 0, "fixture: Kc starts fresh");
    assert_eq!(
        t.key_specs[kb].head, 0,
        "fixture: Kb starts fresh after the close"
    );
    engine_matches(&format!("max_back_close_{m}"), &ins, &lever(m), &t);
}

/// 20 value-less key pages in a row between a partial page and the next
/// range (`max_back` 4).
pub fn twenty_valueless(golden: u64) {
    let mut spec = vec![vec![(0, 5000)]];
    spec.extend(inline_groups(20));
    spec.push(vec![(0, 1000)]);
    let ins = groups(&spec, 0x113_0003);
    let t = golden_case("twenty_valueless", &ins, &lever(4), golden);
    assert_eq!(
        t.key_specs[21].head, 0,
        "fixture: the range after 20 starts fresh"
    );
    assert!(
        (1..=20).all(|k| t.records[k] == crate::ilv_map_util::Rec::Zero),
        "fixture: 20 records 0x00"
    );
    engine_matches("twenty_valueless", &ins, &lever(4), &t);
}

/// A 64-page range with `head > 0` (63 own pages) and one with `head` 0
/// (64 own pages), and the 64-page bound closing a key page (rule 4).
pub fn range_64(golden: u64) {
    let big = 65_536;
    let ins = groups(
        &[
            vec![(0, 1000)],
            vec![(0, big), (1, big), (2, big), (3, big - 1000)],
            vec![(0, big), (1, big), (2, big), (3, big)],
            vec![(0, 600)],
            vec![(0, big), (1, big), (2, big), (3, big), (4, 600)],
            inline_groups(1).remove(0),
        ],
        0x113_0004,
    );
    let t = golden_case("range_64", &ins, &lever(4), golden);
    let s1 = &t.key_specs[1];
    assert_eq!(
        (s1.head, s1.covered()),
        (1000, 64),
        "fixture: K1 covers 64 pages from head 1000"
    );
    let s2 = &t.key_specs[2];
    assert_eq!(
        (s2.head, s2.covered()),
        (0, 64),
        "fixture: K2 covers 64 own pages"
    );
    assert!(
        t.closed_by.contains(&"rule 4: head + range past 64 pages"),
        "fixture: the 64-page bound closes a key page: {:?}",
        t.closed_by
    );
    engine_matches("range_64", &ins, &lever(4), &t);
}

/// A table with no out-of-line value under `Interleaved`: 4,065 key pages,
/// so its map is `ceil(4,065 / 4,064)` = 2 pages of `0x00` records.
pub fn no_out_of_line(golden: u64) {
    let ins = groups(&inline_groups(4065), 0x113_0005);
    let t = golden_case("no_out_of_line", &ins, &lever(4), golden);
    assert_eq!(t.footer.key_pages, 4065, "fixture: key pages");
    assert_eq!(t.map_pages, 2, "fixture: ceil(4065 / 4064) map pages");
    assert!(
        t.records
            .iter()
            .all(|r| *r == crate::ilv_map_util::Rec::Zero)
    );
    engine_matches("no_out_of_line", &ins, &lever(4), &t);
}

/// A table of one entry (a 5,000-byte stream value).
pub fn one_entry(golden: u64) {
    let ins = vec![put(b"only", 7, Mix(0x113_0006).bytes(5000))];
    let t = golden_case("one_entry", &ins, &lever(4), golden);
    assert_eq!(
        t.footer.group_pages, 3,
        "fixture: a key page and two value pages"
    );
    engine_matches("one_entry", &ins, &lever(4), &t);
}

/// A value page shared by 3 key pages (K0's tail, K1 whole, K2's head).
pub fn shared_by_three(golden: u64) {
    let ins = groups(
        &[vec![(0, 5000)], vec![(0, 600)], vec![(0, 3000)]],
        0x113_0007,
    );
    let t = golden_case("shared_by_three", &ins, &lever(4), golden);
    assert_eq!(
        t.covering(2),
        vec![0, 3, 4],
        "fixture: page 2's covering key pages"
    );
    engine_matches("shared_by_three", &ins, &lever(4), &t);
}

/// A value page shared by `max_back + 1` = 5 key pages (`max_back` 4).
pub fn shared_by_max_back_plus_one(golden: u64) {
    let ins = groups(
        &[
            vec![(0, 5000)],
            vec![(0, 600)],
            vec![(0, 600)],
            vec![(0, 600)],
            vec![(0, 600)],
            vec![(0, 600)],
        ],
        0x113_0008,
    );
    let t = golden_case("shared_by_max_back_plus_one", &ins, &lever(4), golden);
    assert_eq!(
        t.covering(2),
        vec![0, 3, 4, 5, 6],
        "fixture: page 2 has 5 covering key pages"
    );
    assert_eq!(
        t.key_specs[5].head, 0,
        "fixture: the 6th range starts fresh"
    );
    engine_matches("shared_by_max_back_plus_one", &ins, &lever(4), &t);
}

/// §I.2.2 "Bytes": a key page that opens more than `max_back` pages past
/// the partial page computes its fit with the head after the close (0).
/// Its last entry (an inline filler) fits only with `head` 0: with the
/// partial page's stale head (904), its range would cover one more page
/// and the page would need one more `rhash` entry (8 B).
pub fn post_close_head(golden: u64) {
    let rc = lever(4);
    let mut ins = groups(
        &{
            let mut s = vec![vec![(0, 5000)]];
            s.extend(inline_groups(5));
            s
        },
        0x113_0009,
    );
    // The critical group (group 6): a 7,692-byte value, 14 inline values
    // of 250 B, and the filler sized to fill the page at head 0.
    let mut mix = Mix(0x113_0010);
    let mut seq = 5000;
    let mut crit: Vec<In> = Vec::new();
    crit.push(put(&gkey(6, 0), seq, mix.bytes(2 * PAGE - 500)));
    for i in 1..15 {
        seq += 1;
        crit.push(put(&gkey(6, i), seq, mix.bytes(250)));
    }
    let layout_end = |crit: &[In], head: u16| {
        let es: Vec<Ent> = place_entries(crit, &rc)
            .into_iter()
            .map(|p| p.ent)
            .collect();
        let mut s = PageSpec::new(100, es);
        s.head = head;
        s.base = if head > 0 { 98 } else { 101 };
        crate::ilv_page_util::layout(&s).end
    };
    let filler = (1..=rc.c)
        .rev()
        .find(|&l| {
            let mut c = crit.clone();
            c.push(put(&gkey(6, 15), seq + 1, vec![0x5A; l]));
            layout_end(&c, 0) <= PAYLOAD_END
        })
        .expect("fixture: a filler fits");
    crit.push(put(&gkey(6, 15), seq + 1, mix.bytes(filler)));
    assert!(
        layout_end(&crit, 0) <= PAYLOAD_END,
        "fixture: fits at head 0"
    );
    assert!(
        layout_end(&crit, 904) > PAYLOAD_END,
        "fixture: the stale head would not fit the filler"
    );
    ins.extend(crit);
    let t = golden_case("post_close_head", &ins, &rc, golden);
    let k = &t.key_specs[6];
    assert_eq!(
        (k.head, k.entries.len()),
        (0, 16),
        "fixture: the critical key page holds all 16 entries at head 0"
    );
    engine_matches("post_close_head", &ins, &rc, &t);
}

/// The placement order (§I.4.1 step 1, m3): a value above 65,536 B raw
/// goes to the large region; one of exactly 65,536 B to the stream.
///
/// The spec's case is a value above 65,536 B raw whose **stored** length
/// would be under `inline_value_max`; with codec 0 (before C3) the stored
/// length is the raw length, so this pins the raw-length test only.
pub fn placement_order(golden: u64) {
    let mut mix = Mix(0x113_0011);
    let ins = vec![
        put(b"p0", 10, mix.bytes(65_537)),
        put(b"p1", 11, mix.bytes(65_536)),
        put(b"p2", 12, mix.bytes(600)),
    ];
    let t = golden_case("placement_order", &ins, &lever(4), golden);
    let es = &t.key_specs[0].entries;
    assert!(
        matches!(es[0].v, V::Large { .. }),
        "fixture: 65,537 B is large"
    );
    assert!(
        matches!(es[1].v, V::Run(_)),
        "fixture: 65,536 B is in the stream"
    );
    assert_eq!(
        t.footer.large_pages, 18,
        "fixture: one directory page and 17 pages"
    );
    engine_matches("placement_order", &ins, &lever(4), &t);
}

/// Rule 5 on an ILV table (M1): `C` = 64, `S` = 128, `R` = 2; 100-byte
/// stream values. The cap closes K0 at 81 values (8,100 B); K1 continues
/// at head 4,004 and also holds 81: the cap counts the range bytes, not
/// the head.
pub fn rule5_closes(golden: u64) {
    let rc = RefCfg {
        c: 64,
        o: 0,
        tie: 75,
        s: 128,
        r: 2,
        lean: false,
        max_back: 4,
    };
    let mut mix = Mix(0x113_0012);
    let ins: Vec<In> = (0..200u64)
        .map(|i| put(format!("r5/{i:05}").as_bytes(), 100 + i, mix.bytes(100)))
        .collect();
    let t = golden_case("rule5_closes", &ins, &rc, golden);
    assert_eq!(
        t.closed_by[0], "rule 5: the small-value run cap",
        "fixture: K0's close"
    );
    assert_eq!(t.key_specs[0].entries.len(), 81, "fixture: K0 holds 81");
    assert_eq!(
        (t.key_specs[1].head, t.key_specs[1].entries.len()),
        (4004, 81),
        "fixture: K1 continues and holds 81"
    );
    engine_matches("rule5_closes", &ins, &rc, &t);
}

/// The tie rule's run share on an ILV table (M1): `C` = 64, `S` = 128,
/// `R` = 2, tie 75, 100-byte stream values, three key prefixes of 70, 40
/// and 30 keys. At the second prefix K0's range (7,000 B) reaches 75% of
/// `R × 4,096` and the tie rule closes it. At the third, K1's range is
/// 4,000 B (under 6,144 B; with its head of 2,904 it would be over): no
/// close.
pub fn tie_run_share(golden: u64) {
    let rc = RefCfg {
        c: 64,
        o: 0,
        tie: 75,
        s: 128,
        r: 2,
        lean: false,
        max_back: 4,
    };
    let mut mix = Mix(0x113_0013);
    let mut ins = Vec::new();
    let mut seq = 100;
    for (pfx, n) in [(0, 70), (1, 40), (2, 30)] {
        for i in 0..n {
            seq += 1;
            let k = format!("t{pfx:02}-tie-run-share/{i:03}");
            ins.push(put(k.as_bytes(), seq, mix.bytes(100)));
        }
    }
    let t = golden_case("tie_run_share", &ins, &rc, golden);
    assert_eq!(
        t.closed_by[0], "rule 3: the tie rule",
        "fixture: K0's close"
    );
    assert_eq!(
        t.key_specs[0].entries.len(),
        70,
        "fixture: K0 holds the first prefix"
    );
    assert_eq!(
        (t.key_specs.len(), t.key_specs[1].entries.len()),
        (2, 70),
        "fixture: K1 holds the second and third prefixes"
    );
    engine_matches("tie_run_share", &ins, &rc, &t);
}

// ───────────────────────────── the eager close (B1) ─────────────────────────────

/// What a [`super::RecSink`]-like sink records, shared with the test.
#[derive(Debug, Default)]
pub struct Log {
    pub adds: usize,
    pub finishing: bool,
    pub appended: usize,
    /// `(pages, adds before the call, during finish)`.
    pub calls: Vec<(usize, usize, bool)>,
}

#[derive(Debug, Default)]
pub struct LogSink {
    pub log: Arc<Mutex<Log>>,
    pub pages: Vec<PageBuf>,
}

impl PageSink for LogSink {
    fn append(&mut self, page: &PageBuf) -> gluon_storage::Result<()> {
        self.append_pages(std::slice::from_ref(page))
    }

    fn append_pages(&mut self, pages: &[PageBuf]) -> gluon_storage::Result<()> {
        let mut l = self.log.lock().unwrap();
        let (adds, fin) = (l.adds, l.finishing);
        l.calls.push((pages.len(), adds, fin));
        l.appended += pages.len();
        self.pages.extend_from_slice(pages);
        Ok(())
    }

    fn finish(&mut self) -> gluon_storage::Result<()> {
        Ok(())
    }
}

/// Everything but the builder's page buffer that `buffered_bytes` may
/// count on the B1 lists (filter hashes, one 64 KiB chunk and the next;
/// level 0; the open page's keys, values and entries; the staging page):
/// an allowance, not a measurement.
pub const OTHER_BUFFERS: u64 = 256 << 10;

/// B1, adversarial memory (§I.2.2, §I.4.3): one out-of-line value leaves
/// a partial page, then `130 + m + DRAIN_PAGES + 16` key pages hold only
/// inline values. The eager close is observed at the sink: the partial
/// page and the key pages after it reach the sink before `finish`, and
/// after every `add` at most `97 + m` pages have been made and not yet
/// appended (the pages made are at least the logical page of the key page
/// that took the entry, plus one). `buffered_bytes` stays within
/// `ilv_held(o)` plus the other buffers after every `add`.
pub fn adversarial_memory(m: u32) {
    let rc = lever(m);
    let n_inline = 130 + m as usize + DRAIN_PAGES + 16;
    let mut spec = vec![vec![(0, 5000)]];
    spec.extend(inline_groups(n_inline));
    let ins = groups(&spec, 0x113_0020 + u64::from(m));
    let t = ref_ilv(&ins, &rc);
    // Logical page of each entry's key page.
    let mut page_of: Vec<u32> = Vec::with_capacity(ins.len());
    for s in &t.key_specs {
        page_of.extend(std::iter::repeat_n(s.page_no, s.entries.len()));
    }
    let c = 2u32;
    assert_eq!(
        t.key_specs[1].page_no,
        c + 1,
        "fixture: the partial page is page 2"
    );
    let log = Arc::new(Mutex::new(Log::default()));
    let sink = LogSink {
        log: Arc::clone(&log),
        pages: Vec::new(),
    };
    let what = format!("adversarial_memory max_back {m}");
    let mut b = Table2Builder::new(sink, rc.table_options(), ID)
        .unwrap_or_else(|e| panic!("{what}: new: {e}"));
    let cap = capacity_pages(m);
    for (i, e) in ins.iter().enumerate() {
        b.add(&e.key, e.seq, e.kind, &e.value)
            .unwrap_or_else(|err| panic!("{what}: add {i}: {err}"));
        let appended = {
            let mut l = log.lock().unwrap();
            l.adds = i + 1;
            l.appended
        };
        let made = page_of[i] as usize + 1;
        assert!(
            made.saturating_sub(appended) <= cap,
            "{what}: after add {i} (key page {}), {} pages made and not appended, over {cap}",
            page_of[i],
            made - appended
        );
        let bb = b.buffered_bytes();
        assert!(
            bb <= ilv_held(m) + OTHER_BUFFERS,
            "{what}: after add {i}, buffered_bytes {bb} over ilv_held {} + {OTHER_BUFFERS}",
            ilv_held(m)
        );
    }
    let before_finish = log.lock().unwrap().appended;
    let last_page = t.key_specs.last().unwrap().page_no as usize;
    assert!(
        before_finish >= last_page + 1 - DRAIN_PAGES - 1 && before_finish > c as usize,
        "{what}: {before_finish} pages appended before finish; the partial page {c} and the \
         key pages after it (up to page {last_page}) must reach the sink before finish"
    );
    log.lock().unwrap().finishing = true;
    let (sink, _) = b.finish().unwrap_or_else(|e| panic!("{what}: finish: {e}"));
    assert_same(&sink.pages, &t, &what);
}

/// §I.4.3's entry list that fills the page buffer: 15 one-page groups, a
/// key page with a 64-page range that ends in a partial page, `m`
/// inline-only key pages, then a 65,536-byte value that closes the last
/// of them (its add closes that key page, pads the partial page, opens a
/// key page and appends 16 pages, before the drain).
pub fn capacity_list(m: u32) -> Vec<In> {
    let big = 65_536;
    let mut spec = inline_groups(15);
    spec.push(vec![
        (0, big),
        (1, big),
        (2, big),
        (3, 63 * PAGE + 1000 - 3 * big),
    ]);
    spec.extend(inline_groups(m as usize));
    spec.push(vec![(0, big)]);
    groups(&spec, 0x113_0030 + u64::from(m))
}

/// The capacity pin (§I.4.3): the page buffer's capacity is exactly
/// `97 + m` pages when the builder is created, after every `add` and
/// before `finish`; its length reaches the capacity on
/// [`capacity_list`]; the build succeeds with the reference's bytes.
pub fn capacity(m: u32) {
    let rc = lever(m);
    let ins = capacity_list(m);
    let t = ref_ilv(&ins, &rc);
    assert_eq!(t.key_specs[15].covered(), 64, "fixture: a 64-page range");
    let what = format!("capacity max_back {m}");
    let cap = capacity_pages(m);
    let mut b = Table2Builder::new(MemSink::default(), rc.table_options(), ID)
        .unwrap_or_else(|e| panic!("{what}: new: {e}"));
    assert_eq!(
        b.page_buffer().capacity,
        cap,
        "{what}: capacity at creation"
    );
    for (i, e) in ins.iter().enumerate() {
        b.add(&e.key, e.seq, e.kind, &e.value)
            .unwrap_or_else(|err| panic!("{what}: add {i}: {err}"));
        let pb = b.page_buffer();
        assert_eq!(pb.capacity, cap, "{what}: capacity after add {i}: {pb:?}");
        assert!(
            pb.len <= cap && pb.peak <= cap,
            "{what}: after add {i}: {pb:?}"
        );
    }
    let pb = b.page_buffer();
    assert_eq!(
        pb.peak, cap,
        "{what}: the buffer's length reaches its capacity: {pb:?}"
    );
    let (sink, _) = b.finish().unwrap_or_else(|e| panic!("{what}: finish: {e}"));
    assert_same(&sink.pages, &t, &what);
}
