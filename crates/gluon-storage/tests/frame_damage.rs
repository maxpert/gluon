//! Damaged tables: an error or the right answer, never a panic, a large
//! allocation or a read past the file.
//!
//! Each length and flag is made wrong twice: with the old checksum, which
//! must catch it, and with a new one, so that the rules behind the checksum
//! are tested too.

#[path = "frame_util/alloc.rs"]
mod alloc;
mod frame_util;

use std::sync::Arc;

use frame_util::*;
use gluon_storage::compress::Codec;
use gluon_storage::error::{Error, Result};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::page::{ObjectIdentity, PageBuf};
use gluon_storage::range_del::FragListBuilder;
use gluon_storage::table::{Got, Reader, Table, TableBuilder};
use gluon_storage::table_base::sink::MemSink;

#[global_allocator]
static GLOBAL: alloc::Counting = alloc::Counting;

/// No request may be larger: a read of a long value takes up to 1 MiB.
const LARGE: usize = 2 << 20;

/// All sections: blocks that rows share, end values of one and of more pieces,
/// some that pack, a dictionary, range tombstones, the note, two index levels.
fn table() -> (Vec<Row>, Built) {
    let mut rows = Vec::new();
    for i in 0..700u64 {
        let mut key = format!("key{i:05}").into_bytes();
        key.extend_from_slice(&noise(i + 1, 180));
        match i {
            3 => rows.push(tomb(&key, 900)),
            5 => {
                rows.push(row(&key, 800, noise(5, 5000)));
                rows.push(row(&key, 700, text(5, 6000)));
                rows.push(row(&key, 600, "old"));
            }
            7 => rows.push(row(&key, 500, "")),
            9 => rows.push(row(&key, 400, text(9, 20_000))),
            300 => rows.push(row(&key, 300, noise(9, 100_000))),
            301 => rows.push(row(&key, 301, text(301, 70_000))),
            _ => rows.push(row(&key, 1000 + i, text(i, 100 + i as usize % 300))),
        }
    }
    let mut list = FragListBuilder::with_capacity(2, 2, 4);
    list.push(b"a", Some(b"c"), &[5]).unwrap();
    list.push(b"x", Some(b"z"), &[7]).unwrap();
    let mut b = TableBuilder::new(
        MemSink::default(),
        options(Codec::Simdlz),
        ID,
        Some(dictionary()),
    );
    b.range_dels(Arc::new(list.finish())).unwrap();
    fill(&mut b, &rows);
    let (sink, meta) = b.finish().unwrap();
    assert!(meta.footer.index_levels >= 2);
    assert_eq!(meta.footer.codec.dicts.len(), 1);
    let pages = sink.pages;
    (rows, Built { pages, meta })
}

/// Runs `f` and checks what must hold for every damaged file.
fn guarded<T>(mem: &Mem, what: &str, f: impl FnOnce() -> T) -> T {
    let (out, largest, _) = alloc::measure(f);
    assert!(largest <= LARGE, "{what}: a request of {largest} bytes");
    assert!(!mem.outside(), "{what}: a read past the file");
    out
}

/// Reads every row; the first error, or whether all answers were right.
fn read_all(t: &Table, rows: &[Row]) -> Result<bool> {
    let (mut r, mut out) = (Reader::default(), Vec::new());
    let mut right = true;
    for x in rows {
        for snapshot in [MAX_SEQ, x.seq] {
            let got = t.get(&x.key, snapshot, &mut r, &mut out)?;
            right &= (got, out.clone()) == answer(rows, &x.key, snapshot);
        }
        t.get_part(&x.key, x.seq, 3000..3010, &mut r, &mut out)?;
    }
    Ok(right)
}

/// Opens the changed table and reads the rows near the change.
fn open_and_read(b: &Built, page: usize, p: &PageBuf, rows: &[Row], what: &str) -> Result<bool> {
    let mem = Mem::new(&b.pages);
    mem.put(page * PAGE, p);
    guarded(&mem, what, || {
        let t = Table::open(mem.clone(), b.meta.pages, &ID)?;
        read_all(&t, rows)
    })
}

fn other_values(x: u8) -> [u8; 6] {
    [
        x ^ 1,
        x ^ 0x80,
        0,
        0xFF,
        x.wrapping_add(1),
        x.wrapping_sub(1),
    ]
}

/// Rows whose frames are checked: the special ones and some around them.
fn some(rows: &[Row]) -> Vec<Row> {
    let special = |r: &Row| {
        r.value
            .as_ref()
            .is_none_or(|v| v.len() > 4096 || v.is_empty())
    };
    let mut out: Vec<Row> = rows[..14].to_vec();
    out.extend(rows[14..].iter().filter(|r| special(r)).cloned());
    out.extend(rows.iter().skip(20).step_by(97).cloned());
    out.sort_by(|a, b| (&a.key, b.seq).cmp(&(&b.key, a.seq)));
    out.dedup_by(|a, b| (&a.key, a.seq) == (&b.key, b.seq));
    out
}

#[test]
fn every_page_is_covered_by_its_checksum() {
    let (rows, b) = table();
    let f = &b.meta.footer;
    let frames = frames_of(&b, &rows);
    for no in 0..b.pages.len() {
        let start = frames.iter().find(|f| f.page() == no).map(|f| f.at % PAGE);
        for at in (0..128)
            .step_by(5)
            .chain((128..PAGE).step_by(331))
            .chain([0xFF5, 4095])
        {
            let mut p = b.pages[no];
            p[at] ^= 0x10;
            let what = format!("page {no}, byte {at}");
            if no as u32 >= f.frame_pages {
                let mem = Mem::new(&b.pages);
                mem.put(no * PAGE, &p);
                let got = guarded(&mem, &what, || Table::open(mem.clone(), b.meta.pages, &ID));
                assert!(got.is_err(), "{what}");
            } else if at % 3 == 0 {
                let got = open_and_read(&b, no, &p, &rows, &what);
                if start.is_some_and(|s| at >= s) {
                    assert!(matches!(got, Err(Error::Corruption(_))), "{what}: {got:?}");
                } else {
                    // Zeros behind an end value, and its list, which the note has
                    // too, may change.
                    assert!(!matches!(got, Ok(false)), "{what}");
                }
            }
        }
    }
}

/// A frame whose every byte of the header and the key block is changed and sealed
/// again.
#[test]
fn a_sealed_frame_with_a_wrong_field_is_refused() {
    let rows = vec![
        row("key-a", 9, "one"),
        tomb("key-b", 12),
        row("key-b", 7, "two and more"),
        row("key-cc", 8, ""),
        row("key-d", 11, noise(1, 900)),
        row("key-d", 6, "in the block before"),
        row(
            format!("key-e{}", "-a-long-rest".repeat(4)),
            5,
            noise(2, 3000),
        ),
    ];
    let b = build(&rows, Codec::None, None);
    let frames = frames_of(&b, &rows);
    assert_eq!(frames[0].rows.len(), 6 + usize::from(frames.len() == 1));
    let keys = &frames[0].key_block;
    let (n, w, p) = (usize::from(keys[0]), usize::from(keys[1]), u16_at(keys, 2));
    let (l, s, t) = (usize::from(keys[7]), usize::from(keys[8]), u16_at(keys, 10));
    // Other bytes there give other rows, not a wrong frame: the smallest sequence
    // number, the keys with their lengths, the sequence numbers.
    let lens = if keys[6] & 1 != 0 { n } else { 0 };
    let (from, to) = (20, 20 + p + w * n + lens + t);
    let seqs = to + l * n;
    let kinds = seqs + s * n;
    let mem = Mem::new(&b.pages);
    let table = Table::open(mem.clone(), b.meta.pages, &ID).unwrap();
    for at in 8..16 + keys.len() {
        for x in other_values(b.pages[0][at]) {
            if x == b.pages[0][at] {
                continue;
            }
            let mut page = b.pages[0];
            page[at] = x;
            reseal_frame(&mut page, 0, 0);
            mem.put(0, &page);
            let what = format!("byte {at} = {x:#x}");
            let got = guarded(&mem, &what, || read_all(&table, &rows));
            let k = at.wrapping_sub(16);
            let free = (12..20).contains(&k)
                || (from..to).contains(&k)
                || (seqs..kinds).contains(&k)
                // An empty value and a delete differ in nothing but the kind.
                || (kinds..kinds + n).contains(&k) && (x ^ b.pages[0][at]) == 1;
            assert!(got.is_err() || free, "{what} is accepted");
        }
    }
}

/// Pages that are checked when a table opens.
#[test]
fn a_sealed_section_with_a_wrong_byte_is_safe() {
    let (rows, b) = table();
    // The first ones and those of the long values: a wrong length of a value
    // shows when it is read.
    let long = |r: &&Row| r.value.as_ref().is_some_and(|v| v.len() > 65_536);
    let near: Vec<Row> = (rows[..14].iter())
        .chain(rows[14..].iter().filter(long))
        .cloned()
        .collect();
    let f = &b.meta.footer;
    let note_first = f.index_first - b.meta.footer.note_pages;
    let mut open_only = Vec::new();
    for no in f.frame_pages as usize..b.pages.len() - 1 {
        let filter =
            (f.filter_first..f.filter_first + f.filter_pages_per_plane).contains(&(no as u32));
        let dict = (no as u32) < f.filter_first;
        // Dictionaries and filters are bytes without fields.
        let step = if filter || dict { 211 } else { 3 };
        for at in (0..0x80)
            .chain((0x80..0xFE8).step_by(step))
            .chain(0xFE8..0xFF8)
        {
            let good = b.pages[no];
            for x in [good[at] ^ 1, good[at] ^ 0x80, 0xFF] {
                if x == good[at] {
                    continue;
                }
                let mut p = good;
                p[at] = x;
                reseal(&mut p);
                let what = format!("page {no}, byte {at:#x} = {x:#x}");
                let got = open_and_read(&b, no, &p, &near, &what);
                if at >= 0xFE8 {
                    assert!(got.is_err(), "{what}: the trailer");
                }
                if no as u32 >= f.index_first && at < 0x80 {
                    assert!(got.is_err(), "{what}: the header of an index page");
                }
                if (note_first..f.index_first).contains(&(no as u32)) {
                    let mem = Mem::new(&b.pages);
                    mem.put(no * PAGE, &p);
                    if Table::open(mem, b.meta.pages, &ID).is_ok() {
                        open_only.push((at, x ^ good[at]));
                    }
                }
            }
        }
    }
    // Of a record only the place, the slot and a stored length may change and the
    // table still opens, and only if the value stays inside its frame. The frame
    // number, the length of the value and all that is behind the records may not.
    let records = b.pages[note_first as usize];
    let mut allowed = Vec::new();
    let (mut at, end) = (8, 8 + u32_at(&records, 0));
    while at < end {
        assert!(records[at] < 128, "a frame number of one byte");
        let n = u32_at(&records, at + 3).div_ceil(16_384);
        allowed.extend([at + 1, at + 2]);
        allowed.extend(at + 7..at + 8 + 2 * n);
        at += 8 + 2 * n;
    }
    for (at, change) in open_only {
        assert!(allowed.contains(&at), "byte {at} of the note, {change:#x}");
    }
}

#[test]
fn a_sealed_footer_with_a_wrong_field_is_refused() {
    let (rows, b) = table();
    let near = &some(&rows)[..10];
    let no = b.pages.len() - 1;
    let good = b.pages[no];
    let mut accepted = Vec::new();
    let mut try_one = |at: usize, v: &[u8]| {
        let mut p = good;
        p[at..at + v.len()].copy_from_slice(v);
        if p == good {
            return;
        }
        reseal(&mut p);
        let what = format!("footer {at:#x} = {v:x?}");
        let got = open_and_read(&b, no, &p, near, &what);
        if got.is_ok() && accepted.last() != Some(&at) {
            accepted.push(at);
        }
    };
    for (at, &was) in good.iter().enumerate().take(0xFF8) {
        for x in other_values(was) {
            try_one(at, &[x]);
        }
    }
    // Whole numbers.
    for at in (0x34..0x100).step_by(4).chain((0x900..0xB88).step_by(4)) {
        let v = u32_at(&good, at) as u32;
        for x in [
            0,
            1,
            v.wrapping_add(1),
            v.wrapping_sub(1),
            v / 2,
            1 << 31,
            u32::MAX,
        ] {
            try_one(at, &x.to_le_bytes());
        }
        if at % 8 != 0 {
            continue;
        }
        let x = [1u64 << 32, 1 << 56, u64::MAX, u64::MAX - 1, 1 << 63];
        for x in x {
            try_one(at, &x.to_le_bytes());
        }
    }
    accepted.sort_unstable();
    accepted.dedup();
    println!("footer, accepted: {accepted:x?}");
    // Counts that only a walk over all rows can prove: filter density,
    // entries, keys, tombstones, sequence numbers, bytes, packed
    // bytes; and the smallest key.
    for at in accepted {
        let count = (0x5C..0x60).contains(&at)
            || (0x70..0xAA).contains(&at)
            || (0xF8..0x100).contains(&at)
            || (0x100..0x500).contains(&at);
        assert!(count, "footer field {at:#x} is accepted");
    }
    // Another file length than the caller's.
    let mem = Mem::new(&b.pages);
    for pages in [0, 1, b.meta.pages - 1, b.meta.pages + 1, u32::MAX] {
        let got = guarded(&mem, "pages", || Table::open(mem.clone(), pages, &ID));
        assert!(got.is_err());
    }
}

/// Every checksum in front of a piece, and stored bytes of every piece: with the old
/// checksum they are damage; with a new one a read is safe.
#[test]
fn a_piece_with_a_wrong_byte_is_refused() {
    let (rows, b) = table();
    let all = b.pages.as_flattened();
    let (t, mem) = open(&b);
    let mut pieces = 0;
    for f in &frames_of(&b, &rows) {
        let Some(v) = &f.value else { continue };
        let x = f.rows.last().unwrap();
        let (page_end, mut at) = ((f.page() + 1) * PAGE, f.page() * PAGE + v.at);
        for (no, &len) in v.lens.iter().enumerate() {
            let sum = at + len > page_end;
            let from = at;
            at += len + if sum { 8 } else { 0 };
            if !sum {
                continue;
            }
            pieces += 1;
            for j in (from..from + 8).chain((from + 8..at).step_by(977)) {
                mem.put(j, &[all[j] ^ 0x41]);
                let what = format!("piece {no} of {} bytes, byte {j}", v.raw);
                let (mut r, mut out) = (Reader::default(), Vec::new());
                let got = guarded(&mem, &what, || t.get(&x.key, x.seq, &mut r, &mut out));
                assert!(matches!(got, Err(Error::Corruption(_))), "{what}: {got:?}");
                assert!(out.is_empty(), "{what}");
                if j >= from + 8 {
                    let mut p = all[from + 8..at].to_vec();
                    p[j - from - 8] ^= 0x41;
                    let new = piece_sum(&x.key, x.seq, no as u32, &p);
                    mem.put(from, &new.to_le_bytes());
                    let _ = guarded(&mem, &what, || t.get(&x.key, x.seq, &mut r, &mut out));
                }
                mem.put(from, &all[from..at]);
            }
            let (mut r, mut out) = (Reader::default(), Vec::new());
            t.get(&x.key, x.seq, &mut r, &mut out).unwrap();
            assert!(Some(&out) == x.value.as_ref());
        }
    }
    assert!(pieces > 10, "{pieces} pieces");
}

#[test]
fn another_version_is_named_as_such() {
    let (rows, b) = table();
    let last = b.pages.len() - 1;
    for (page, at, x) in [
        // The flags of a frame.
        (0, 13, 1),
        (0, 13, 0x80),
        (last, 8, 7),
        (last, 8, 9),
        (last, 0x0C, 0x80),
        (last, 0xF1, 0x80),
    ] {
        let mut p = b.pages[page];
        p[at] = x;
        if page == 0 {
            reseal_frame(&mut p, 0, 0);
        } else {
            reseal(&mut p);
        }
        let got = open_and_read(&b, page, &p, &rows[..3], "version");
        assert!(
            matches!(got, Err(Error::UnsupportedVersion { .. })),
            "page {page}, byte {at:#x}: {got:?}"
        );
    }
}

#[test]
fn a_damaged_newer_value_does_not_hide_an_older_one() {
    // The newer value starts in page 0; one stored byte of its first or its last
    // piece is wrong.
    for len in [9000, 300_000] {
        let rows = [row("k", 20, noise(1, len)), row("k", 10, "small and whole")];
        let b = build(&rows, Codec::Simdlz, None);
        assert_eq!(frames_of(&b, &rows)[1].rows.len(), 1);
        for at in [2000, len - 100] {
            let (t, mem) = open(&b);
            let was = b.pages.as_flattened()[at];
            mem.put(at, &[was ^ 1]);
            let what = format!("{len} bytes, byte {at}");
            let (mut r, mut out) = (Reader::default(), Vec::new());
            let got = t.get(b"k", 15, &mut r, &mut out);
            assert_eq!(got.unwrap(), Got::Value { seq: 10, len: 15 }, "{what}");
            assert_eq!(out, b"small and whole", "{what}");
            let got = t.get(b"k", 25, &mut r, &mut out);
            assert!(matches!(got, Err(Error::Corruption(_))), "{what}: {got:?}");
            assert!(out.is_empty(), "{what}");
        }
    }
}

#[test]
fn raw_bytes_without_a_block_are_refused() {
    // 16 empty values: no value block, and no column of lengths.
    let rows: Vec<Row> = (0..16).map(|i| row(format!("key{i:02}"), 5, "")).collect();
    let mut b = build(&rows, Codec::None, None);
    let frame = &frames_of(&b, &rows)[0];
    assert!(frame.blocks.is_empty() && frame.key_block[7] == 0);
    // Every row says 1 byte: a column in front of the packed lengths, which end the
    // key block.
    let mut keys = frame.key_block.clone();
    let at = keys.len() - 2 * 16;
    keys.splice(at..at, [1; 16]);
    keys[7] = 1;
    let p = &mut b.pages[0];
    p[16..16 + keys.len()].copy_from_slice(&keys);
    let len = (keys.len() as u16).to_le_bytes();
    p[8..10].copy_from_slice(&len);
    p[10..12].copy_from_slice(&len);
    reseal_frame(p, 0, 0);
    let (t, _) = open(&b);
    let got = t.get(b"key03", 9, &mut Reader::default(), &mut Vec::new());
    assert!(matches!(got, Err(Error::Corruption(_))), "{got:?}");
}

/// A whole frame with its own checksum in the place of another one, of the same
/// table or of one that differs in its number alone.
#[test]
fn a_frame_in_the_place_of_another_is_refused() {
    let rows: Vec<Row> = (0..200)
        .map(|i| row(format!("k{i:03}"), 5, noise(i, 300)))
        .collect();
    let b = build(&rows, Codec::Simdlz, None);
    let f = frames_of(&b, &rows);
    assert!(f.len() > 3 && f.iter().all(|f| f.at % PAGE == 0));
    let id = ObjectIdentity {
        object_id: ID.object_id + 1,
        ..ID
    };
    let sink = MemSink::default();
    let mut other = TableBuilder::new(sink, options(Codec::Simdlz), id, None);
    fill(&mut other, &rows);
    let other = other.finish().unwrap().0.pages;
    // The same but for the checksum.
    assert!(other[1][8..] == b.pages[1][8..]);
    for (what, page) in [("same table", &b.pages[2]), ("other table", &other[1])] {
        let mem = Mem::new(&b.pages);
        mem.put(PAGE, page);
        let t = Table::open(mem, b.meta.pages, &ID).unwrap();
        let get = |r: &Row| t.get(&r.key, 9, &mut Reader::default(), &mut Vec::new());
        let got = get(&f[1].rows[0]);
        assert!(matches!(got, Err(Error::Corruption(_))), "{what}: {got:?}");
        assert!(
            matches!(get(&f[2].rows[0]), Ok(Got::Value { .. })),
            "{what}"
        );
    }
}
