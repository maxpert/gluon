//! Slice CE: the test gaps folded in from the CA and CD reviews (slice
//! file, "Folded from CD review" item 3, and the CA note).
//!
//! - **CA note (§4.3):** `compress::score_dictionary` applies the 256 KiB
//!   held-out cap itself: given 1 MiB of 1 KiB candidates, it scores at
//!   most `HELD_OUT_BYTES` of them (whole values, so at least
//!   `HELD_OUT_BYTES` less one value).
//! - **Repair, the dictionary id check (`repair::dictionary_start`):** with
//!   no footer, a region after the last group whose bytes do not hash to
//!   an id a key page names is not taken as a dictionary: a table whose
//!   dictionary bytes are damaged keeps those pages in its group region
//!   (ILV: counted in `unreferenced_value_bytes`); deleting the XXH3 / aux
//!   match takes them out. The undamaged control counts 0.
//! - **Repair, a dictionary that ends in a zero byte:** not recognised
//!   (its length is taken to its last non-zero byte), so repair falls back
//!   to the walk: it completes, salvages every raw entry and loses the
//!   packed ones (in lost ranges), and the repaired store reads that.
//! - **An I/O error loading a dictionary is not remembered:** a packed get
//!   whose dictionary read fails returns `Err(Io)`; the next get, the
//!   fault gone, reads the dictionary and answers (a `Corruption` is kept,
//!   CD's `corrupt_dictionary_is_read_once_and_remembered`; an `Io` must
//!   not be).
//!
//! Elsewhere: `TableDicts::mark_pending` per slot (unit test in
//! `src/table_cache.rs`), the iterator charge without a dictionary and
//! `multi_get`'s cross-page scratch (`cd_alloc.rs`), no context across a
//! read for scans and compactions (`cc_pool.rs`).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ce_folded`.

mod audit_util;
mod cc_util;
mod cd_util;
mod verify_util;

use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use gluon_storage::compress::{self, HELD_OUT_BYTES, ValueEncoder};
use gluon_storage::db::ValueLayout;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::page::PAGE_SIZE;
use gluon_storage::repair::{RepairOptions, RepairReport, TableRepair, repair};
use gluon_storage::{Db, Error, WriteBatch};

use cc_util::*;

// ───────────────────────────── CA: the held-out cap ─────────────────────────────

#[test]
fn score_dictionary_applies_the_held_out_cap() {
    let mut r = SimRng::new(0xCE_CA00);
    let train: Vec<Vec<u8>> = (0..400).map(|_| text(&mut r, 1_024)).collect();
    let samples: Vec<&[u8]> = train.iter().map(Vec::as_slice).collect();
    let dict = compress::train(&samples, 512)
        .expect("train")
        .expect("fixture: 400 KiB of samples trains");
    let held: Vec<Vec<u8>> = (0..1_024).map(|_| text(&mut r, 1_024)).collect();
    let refs: Vec<&[u8]> = held.iter().map(Vec::as_slice).collect();
    let mut enc = ValueEncoder::new().expect("encoder");
    let s = compress::score_dictionary(&mut enc, &dict, &refs, 512);
    assert!(
        s.held_out_raw <= HELD_OUT_BYTES as u64 && s.held_out_raw + 1_024 > HELD_OUT_BYTES as u64,
        "given 1 MiB of 1 KiB candidates, score_dictionary scored {} raw B: want at most \
         {HELD_OUT_BYTES} (the §4.3 cap) and no fewer than one value under it: {s:?}",
        s.held_out_raw
    );
}

// ───────────────────────────── repair ─────────────────────────────

fn run_repair(fx: &Fixture, fs: &SimFs, what: &str) -> RepairReport {
    let ro = RepairOptions::new(fx.opts.clone());
    no_panic(|| repair(verify_util::arc(fs), verify_util::dir(), &ro))
        .unwrap_or_else(|p| panic!("{what}: repair panicked: {p}"))
        .unwrap_or_else(|e| panic!("{what}: repair returned Err: {e:?}"))
}

fn table<'a>(r: &'a RepairReport, number: u64, what: &str) -> &'a TableRepair {
    r.tables
        .iter()
        .find(|t| t.number == number)
        .unwrap_or_else(|| panic!("{what}: table {number} is not in the report: {r:?}"))
}

/// The ILV dictionary fixture with no large region and its largest key
/// raw (as `cc_repair::lost_footer_does_not_walk_the_dictionary_region`).
fn ilv_dict_fixture() -> Fixture {
    let spec = Spec::new(Shape::L1, ilv4(), true)
        .with_value(LARGE_AT, b"no large value here".to_vec(), None)
        .with_value(KEYS - 1, text(&mut SimRng::new(0xCD_0001), 60), None);
    let fx = packed_store(&spec);
    assert!(
        fx.table.large_pages().is_empty(),
        "fixture: no large region"
    );
    assert!(
        fx.table.footer.codec.dict_pages > 0,
        "fixture: a dictionary region"
    );
    fx
}

/// `repair::dictionary_start`'s XXH3 / aux match: a damaged dictionary
/// region is not skipped as a dictionary (§3.3 "XXH3-64 of its bytes is
/// its id, whose low 32 bits a key page names in `aux`").
#[test]
fn lost_footer_keeps_a_region_whose_id_matches_no_key_page() {
    let clean = ilv_dict_fixture();
    let what = format!("{}: footer damaged", clean.what());
    edit_byte(&clean, clean.table.pages() - 1, 0x200, |b| b ^ 0x01);
    let r = run_repair(&clean, &clean.fs, &what);
    assert_eq!(
        table(&r, clean.table.meta.number, &what).unreferenced_value_bytes,
        0,
        "{what}: control: the dictionary region is recognised"
    );

    let fx = ilv_dict_fixture();
    let dict = fx.table.footer.codec.dict_first;
    let what = format!("{}: dictionary byte 0 and the footer damaged", fx.what());
    // Both edits in one image (`edit_byte` starts from the fixture's bytes
    // each time).
    let mut bytes = fx.table.bytes.clone();
    let d = dict as usize * PAGE_SIZE;
    bytes[d] = if bytes[d] == 0xFF {
        0xFE
    } else {
        (bytes[d] ^ 0x80) | 0x01
    };
    let f = (fx.table.pages() as usize - 1) * PAGE_SIZE + 0x200;
    bytes[f] ^= 0x01;
    verify_util::rewrite(&*fx.dyn_fs(), &fx.table.path, &bytes);
    let r = run_repair(&fx, &fx.fs, &what);
    let tr = table(&r, fx.table.meta.number, &what);
    assert!(
        tr.unreferenced_value_bytes
            >= u64::from(fx.table.footer.codec.dict_pages) * PAGE_SIZE as u64 / 2,
        "{what}: the damaged region's id matches no key page's aux, so it is not a \
         dictionary and stays in the group region: unreferenced_value_bytes {} (dictionary \
         pages {}): {tr:?}",
        tr.unreferenced_value_bytes,
        fx.table.footer.codec.dict_pages
    );
    let packed = fx.packed_keys();
    assert_eq!(
        tr.entries_recovered,
        KEYS - packed.len() as u64,
        "{what}: every raw entry salvaged: {tr:?}"
    );
}

/// The `dictionary_start` fallback: a dictionary whose last byte is zero.
#[test]
fn lost_footer_with_a_dictionary_ending_in_zero_falls_back_to_the_walk() {
    for layout in [ValueLayout::Runs, ilv4()] {
        let spec = Spec::new(Shape::L1, layout, true);
        let what = format!("{}: dictionary ends in zero", spec.name());
        // The engine's raw table, repacked with a source ending in zeros.
        let fs = SimFs::new();
        let o = opts(layout);
        let db = Db::open(verify_util::arc(&fs), verify_util::dir(), o.clone()).unwrap();
        let mut b = WriteBatch::new();
        let mut model: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
        for i in 0..KEYS {
            let v = spec.value_of(i);
            b.put(&key(i), &v);
            model.insert(key(i), v);
        }
        db.write(&b, true).unwrap();
        db.flush().unwrap();
        db.compact_all().unwrap();
        db.close().unwrap();
        let t = verify_util::sim_tables(&fs).remove(0);
        let src = [dict_source(), vec![0u8; 5]].concat();
        let none = BTreeMap::new();
        let rp = repack(
            &fs,
            &t,
            &RepackSpec {
                layout,
                dict_source: Some(&src),
                plants: &[],
                forced: &none,
                twin: Twin::Packed,
            },
            &what,
        );
        let d = rp.dict.clone().expect("fixture: a dictionary");
        assert_eq!(
            d.last(),
            Some(&0),
            "fixture: the dictionary's last byte is zero"
        );
        install_tables(&fs, &[&rp]);
        let packed: Vec<Vec<u8>> = rp
            .ents
            .iter()
            .filter(|e| e.is_packed())
            .map(|e| e.key.clone())
            .collect();
        assert!(!packed.is_empty(), "{what}: fixture: packed entries");
        let ti = verify_util::sim_tables(&fs).remove(0);
        let mut bytes = ti.bytes.clone();
        let at = bytes.len() - PAGE_SIZE + 0x200;
        bytes[at] ^= 1;
        verify_util::rewrite(&*verify_util::arc(&fs), &ti.path, &bytes);
        let ro = RepairOptions::new(o.clone());
        let r = no_panic(|| repair(verify_util::arc(&fs), verify_util::dir(), &ro))
            .unwrap_or_else(|p| panic!("{what}: repair panicked: {p}"))
            .unwrap_or_else(|e| panic!("{what}: repair returned Err: {e:?}"));
        let tr = table(&r, ti.meta.number, &what);
        assert_eq!(
            tr.entries_recovered,
            KEYS - packed.len() as u64,
            "{what}: every raw entry salvaged: {tr:?}"
        );
        for k in &packed {
            assert!(
                tr.lost_ranges.iter().any(|lr| lr.contains(k)),
                "{what}: packed key {} in no lost range: {:?}",
                show(k),
                tr.lost_ranges
            );
        }
        let db = Db::open(verify_util::arc(&fs), verify_util::dir(), o.clone())
            .unwrap_or_else(|e| panic!("{what}: open the repaired store: {e}"));
        for (k, v) in &model {
            let want = (!packed.contains(k)).then_some(v);
            check_get(&db, k, want, false, &what);
        }
        db.close().unwrap();
    }
}

// ───────────────────────────── an I/O error loading a dictionary ─────────────────────────────

/// Forwards to a `SimFs`; while armed, fails every read of a table file
/// that touches `[lo, hi)`.
#[derive(Debug, Clone)]
struct FailRange {
    inner: SimFs,
    armed: Arc<AtomicBool>,
    lo: Arc<AtomicU64>,
    hi: Arc<AtomicU64>,
    failed: Arc<AtomicU64>,
}

#[derive(Debug)]
struct FailReader {
    inner: Arc<dyn ReadableFile>,
    table: bool,
    fs: FailRange,
}

impl FailReader {
    fn check(&self, offset: u64, len: usize) -> io::Result<()> {
        let f = &self.fs;
        if self.table
            && f.armed.load(Ordering::SeqCst)
            && offset < f.hi.load(Ordering::SeqCst)
            && offset + len as u64 > f.lo.load(Ordering::SeqCst)
        {
            f.failed.fetch_add(1, Ordering::SeqCst);
            return Err(io::Error::other("injected: dictionary read"));
        }
        Ok(())
    }
}

impl ReadableFile for FailReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.check(offset, buf.len())?;
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.check(offset, len)?;
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for FailRange {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(Arc::new(FailReader {
            inner: self.inner.open(path)?,
            table: path.extension().is_some_and(|e| e == "gtb"),
            fs: self.clone(),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
}

/// CD's `slot_dict` keeps a `Corruption` as `Bad` and must not keep an
/// `Io`: the next read tries the region again.
#[test]
fn an_io_error_loading_a_dictionary_is_not_remembered() {
    for layout in [ValueLayout::Runs, ilv4()] {
        let fx = packed_store(&Spec::new(Shape::L1, layout, true));
        let what = format!("{}: dictionary read fails once", fx.what());
        let c = &fx.table.footer.codec;
        let lo = u64::from(c.dict_first) * PAGE_SIZE as u64;
        let hi = lo + u64::from(c.dict_pages) * PAGE_SIZE as u64;
        let fs = FailRange {
            inner: fx.fs.clone(),
            armed: Arc::new(AtomicBool::new(false)),
            lo: Arc::new(AtomicU64::new(lo)),
            hi: Arc::new(AtomicU64::new(hi)),
            failed: Arc::new(AtomicU64::new(0)),
        };
        let db = Db::open(Arc::new(fs.clone()), verify_util::dir(), fx.opts.clone())
            .unwrap_or_else(|e| panic!("{what}: open: {e}"));
        db.check_table_cache()
            .unwrap_or_else(|e| panic!("{what}: load the tables: {e}"));
        let k = fx.nth_packed(fx.first_kind2()).key.clone();
        fs.armed.store(true, Ordering::SeqCst);
        let got = no_panic(|| db.get(&k)).unwrap_or_else(|p| panic!("{what}: get panicked: {p}"));
        assert!(
            fs.failed.load(Ordering::SeqCst) > 0,
            "{what}: fixture: the first packed get read the dictionary region"
        );
        assert!(
            matches!(got, Err(Error::Io(_))),
            "{what}: the get whose dictionary read failed: want Err(Io), got {:?}",
            got.map(|v| v.map(|v| v.len()))
        );
        fs.armed.store(false, Ordering::SeqCst);
        check_get(
            &db,
            &k,
            fx.model[&k].as_ref(),
            false,
            &format!("{what}: after the fault"),
        );
        for e in fx.packed().iter().take(30) {
            check_get(&db, &e.key, fx.model[&e.key].as_ref(), false, &what);
        }
        db.close().unwrap();
    }
}
