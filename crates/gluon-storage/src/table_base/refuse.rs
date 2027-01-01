//! Tells a table that another version wrote from a damaged one. A repair must not
//! take one for the other: it moves a damaged table away.

use std::path::Path;

use gluon_simd::Kernels;

use super::footer::{footer_identity, newer_footer};
use super::pages::*;
use crate::coding::{get_u32, get_u64};
use crate::error::Result;
use crate::fs::ReadableFile;
use crate::page::index::PAGE_TYPE_INDEX;
use crate::page::{is_newer, newer_error};

/// Repair: `UnsupportedVersion` naming `path` if another version wrote the
/// footer or an index page of the table file `file`. Reads every page once,
/// [`NEWER_SCAN_PAGES`] at a time, so that a repair decides before it salvages
/// or moves anything; a page is hashed only when its trailer names itself, and
/// judged only when it verifies. The footer is judged first: its version says
/// more than a page written under it. `listed` is the identity the manifest
/// records, if it lists the table; the one the last page names itself is tried
/// too, so a table with neither has no page that verifies. What does not read
/// is left to the salvage.
pub(crate) fn refuse_other_version(
    file: &dyn ReadableFile,
    path: &Path,
    listed: Option<ObjectIdentity>,
    k: &Kernels,
) -> Result<()> {
    let pages = u32::try_from(file.len() / PAGE_SIZE as u64).unwrap_or(u32::MAX);
    let Some(last) = pages.checked_sub(1) else {
        return Ok(());
    };
    let mut b: PageBuf = [0u8; PAGE_SIZE];
    let own = file
        .read_exact_at(u64::from(last) * PAGE_SIZE as u64, &mut b)
        .is_ok()
        .then(|| footer_identity(&b));
    let ids = [listed, own.filter(|o| Some(*o) != listed)];
    for id in ids.iter().flatten() {
        other_version_of(&b, last, id, k).map_err(|e| e.in_file(|| path.to_path_buf()))?;
    }
    let mut buf = vec![[0u8; PAGE_SIZE]; NEWER_SCAN_PAGES.min(pages) as usize];
    let mut first = 0u32;
    while first < pages {
        let n = NEWER_SCAN_PAGES.min(pages - first);
        let win = &mut buf[..n as usize];
        let at = u64::from(first) * PAGE_SIZE as u64;
        if file.read_exact_at(at, win.as_flattened_mut()).is_err() {
            // One bad sector must not hide the pages around it.
            for (i, p) in win.iter_mut().enumerate() {
                if file.read_exact_at(at + (i * PAGE_SIZE) as u64, p).is_err() {
                    p.fill(0);
                }
            }
        }
        for (no, p) in (first..).zip(win.iter()) {
            if get_u32(p, T_PAGE_NO) != no {
                continue;
            }
            for id in ids.iter().flatten() {
                other_version_of(p, no, id, k).map_err(|e| e.in_file(|| path.to_path_buf()))?;
            }
        }
        first += n;
    }
    Ok(())
}

/// Pages [`refuse_other_version`] reads at once.
const NEWER_SCAN_PAGES: u32 = 64;

/// `UnsupportedVersion` if `b` verifies as page `no` of object `id` and is another
/// version's footer or index page.
fn other_version_of(b: &PageBuf, no: u32, id: &ObjectIdentity, k: &Kernels) -> Result<()> {
    let t = b[T_PAGE_TYPE];
    if get_u64(b, T_OBJECT_ID) != id.object_id {
        return Ok(());
    }
    match t {
        PAGE_TYPE_FOOTER => newer_footer(b, no, id, k).map_or(Ok(()), Err),
        PAGE_TYPE_INDEX if is_newer(b) && sealed_ok(b, id.seed(), k) => Err(newer_error(b)),
        _ => Ok(()),
    }
}
