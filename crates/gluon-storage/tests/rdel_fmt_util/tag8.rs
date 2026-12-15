//! The reference encoder of manifest tag 8 `AddTable3` (design 05 §2.4),
//! written from the spec and independent of `manifest.rs`. Self-contained
//! (it uses only `gluon_storage::manifest::TableMeta`), so that
//! `g3b_format.rs` and `manifest_crash.rs` can include it with `#[path]`.
//!
//! ```text
//! u8 tag = 8, then tag 7's fields in tag 7's order:
//!   u8 level, u64 number, u32 pages, u64 nonce, 16 B store_uuid,
//!   u32 origin_shard, bytes smallest, bytes largest,
//!   u64 min_seq, u64 max_seq, u64 entries
//! then u8 bound_flags, u32 rd_fragments, u64 rd_min_seq, u64 rd_max_seq,
//!   u64 rd_covered
//! ```
//!
//! Integers little-endian; `bytes` is a canonical LEB128 length, then the
//! bytes. `pages` is `size / 4096` (whole pages).

#![allow(dead_code)]

use gluon_storage::manifest::TableMeta;

/// Tag 8's five fields, raw (so hostile values can be written).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rd8 {
    pub bound_flags: u8,
    pub fragments: u32,
    pub min_seq: u64,
    pub max_seq: u64,
    pub covered: u64,
}

fn varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn bytes(out: &mut Vec<u8>, b: &[u8]) {
    varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

/// Tag 7's fields of `m` at `level` (without the tag byte).
pub fn tag7_fields(level: u8, m: &TableMeta) -> Vec<u8> {
    assert_eq!(m.size % 4096, 0, "fixture: size in whole pages");
    let mut p = vec![level];
    p.extend_from_slice(&m.number.to_le_bytes());
    p.extend_from_slice(&u32::try_from(m.size / 4096).unwrap().to_le_bytes());
    p.extend_from_slice(&m.nonce.to_le_bytes());
    p.extend_from_slice(&m.store_uuid);
    p.extend_from_slice(&m.origin_shard.to_le_bytes());
    bytes(&mut p, &m.smallest);
    bytes(&mut p, &m.largest);
    p.extend_from_slice(&m.min_seq.to_le_bytes());
    p.extend_from_slice(&m.max_seq.to_le_bytes());
    p.extend_from_slice(&m.entries.to_le_bytes());
    p
}

/// Tag 8 for `m` at `level` with the raw fields `rd`.
pub fn tag8_raw(level: u8, m: &TableMeta, rd: Rd8) -> Vec<u8> {
    let mut p = vec![8];
    p.extend_from_slice(&tag7_fields(level, m));
    p.push(rd.bound_flags);
    p.extend_from_slice(&rd.fragments.to_le_bytes());
    p.extend_from_slice(&rd.min_seq.to_le_bytes());
    p.extend_from_slice(&rd.max_seq.to_le_bytes());
    p.extend_from_slice(&rd.covered.to_le_bytes());
    p
}

/// Tag 8 for `m` (whose `rd` must be `Some`) at `level`.
pub fn tag8(level: u8, m: &TableMeta) -> Vec<u8> {
    let r = m.rd.expect("fixture: tag 8 for a table without rd");
    tag8_raw(
        level,
        m,
        Rd8 {
            bound_flags: r.bound_flags,
            fragments: r.fragments,
            min_seq: r.min_seq,
            max_seq: r.max_seq,
            covered: r.covered,
        },
    )
}

/// Tag 7 for `m` at `level` (its `rd` ignored).
pub fn tag7(level: u8, m: &TableMeta) -> Vec<u8> {
    let mut p = vec![7];
    p.extend_from_slice(&tag7_fields(level, m));
    p
}

/// Tag 8 when `m.rd` is `Some`, else tag 7.
pub fn add_tag(level: u8, m: &TableMeta) -> Vec<u8> {
    if m.rd.is_some() {
        tag8(level, m)
    } else {
        tag7(level, m)
    }
}
