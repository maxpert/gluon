//! Flush (design 03 §2.3): a frozen run's pages to a file, unchanged.

use std::io;
use std::path::Path;

use gluon_storage::fs::Fs;

use super::{FrozenRun, PAGE_SIZE};

/// Creates `path` and writes `run`'s pages to it with exactly one append
/// and one sync, both through `fs`. The file then holds exactly
/// [`FrozenRun::bytes`]. Any `Fs` error is returned; nothing panics.
///
/// Not durable in the engine's sense: the spike does not sync the directory.
pub fn flush(run: &FrozenRun, fs: &dyn Fs, path: &Path) -> io::Result<()> {
    let mut file = fs.create(path)?;
    file.append(run.bytes())?;
    file.sync()
}

/// Magic at the end of a [`flush_many`] file.
const RUNS_MAGIC: [u8; 8] = *b"GLNP2RUN";
/// Directory bytes per run: `object_id u64, first_page u32, pages u32`.
const DIR_ENTRY: usize = 16;
/// Footer bytes: `runs u32, reserved u32 (0), magic [u8; 8]`.
const FOOTER: usize = 16;

/// Writes every run of one flush into one file: the runs' pages back to
/// back, in the order given, then a run directory and a footer.
///
/// ```text
/// [run 0 pages][run 1 pages]...[directory][footer]
/// directory: per run, object_id u64, first_page u32, pages u32 (little-endian)
/// footer:    runs u32, reserved u32 = 0, magic "GLNP2RUN"
/// ```
///
/// One `append` per run plus one for the directory and footer, then one
/// file sync and one `sync_dir` of the parent: the per-flush durability
/// steps of M0's table write (the spike writes no manifest). A run's pages
/// keep their own object id and page numbers, so [`read_runs`] can verify
/// each page. Any `Fs` error is returned.
pub fn flush_many(runs: &[FrozenRun], fs: &dyn Fs, path: &Path) -> io::Result<()> {
    let mut tail = Vec::with_capacity(runs.len() * DIR_ENTRY + FOOTER);
    let mut first = 0u64;
    for r in runs {
        let pages = r.page_count() as u64;
        let (f, p) = (u32::try_from(first), u32::try_from(pages));
        let (Ok(f), Ok(p)) = (f, p) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "flush_many: more than u32::MAX pages",
            ));
        };
        tail.extend_from_slice(&r.object_id().to_le_bytes());
        tail.extend_from_slice(&f.to_le_bytes());
        tail.extend_from_slice(&p.to_le_bytes());
        first += pages;
    }
    let n = u32::try_from(runs.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "flush_many: too many runs"))?;
    tail.extend_from_slice(&n.to_le_bytes());
    tail.extend_from_slice(&0u32.to_le_bytes());
    tail.extend_from_slice(&RUNS_MAGIC);

    let mut file = fs.create(path)?;
    for r in runs {
        file.append(r.bytes())?;
    }
    file.append(&tail)?;
    file.sync()?;
    drop(file);
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs.sync_dir(parent)
}

fn corrupt(path: &Path, what: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("{}: {what}", path.display()),
    )
}

/// Reads a [`flush_many`] file back: its runs, in file order. Every length
/// and offset is checked against the file, and every page against its
/// checksum, trailer and layout; corrupt input is `InvalidData`, never a
/// panic.
pub fn read_runs(fs: &dyn Fs, path: &Path) -> io::Result<Vec<FrozenRun>> {
    let data = fs.read_all(path)?;
    if data.len() < FOOTER {
        return Err(corrupt(path, "shorter than the footer"));
    }
    let foot = &data[data.len() - FOOTER..];
    if foot[8..16] != RUNS_MAGIC || foot[4..8] != [0; 4] {
        return Err(corrupt(path, "bad footer"));
    }
    let n = u32::from_le_bytes([foot[0], foot[1], foot[2], foot[3]]) as usize;
    let dir_len = n
        .checked_mul(DIR_ENTRY)
        .filter(|&d| d <= data.len() - FOOTER)
        .ok_or_else(|| corrupt(path, "directory longer than the file"))?;
    let pages_len = data.len() - FOOTER - dir_len;
    if !pages_len.is_multiple_of(PAGE_SIZE) {
        return Err(corrupt(path, "page region is not whole pages"));
    }
    let total_pages = (pages_len / PAGE_SIZE) as u64;
    let dir = &data[pages_len..pages_len + dir_len];
    let mut runs = Vec::with_capacity(n);
    let mut next = 0u64;
    for (i, e) in dir.as_chunks::<DIR_ENTRY>().0.iter().enumerate() {
        let mut id = [0u8; 8];
        id.copy_from_slice(&e[0..8]);
        let id = u64::from_le_bytes(id);
        let first = u64::from(u32::from_le_bytes([e[8], e[9], e[10], e[11]]));
        let pages = u64::from(u32::from_le_bytes([e[12], e[13], e[14], e[15]]));
        if first != next || pages == 0 || first + pages > total_pages {
            return Err(corrupt(
                path,
                format!("directory entry {i} does not tile the pages"),
            ));
        }
        let (a, b) = (
            first as usize * PAGE_SIZE,
            (first + pages) as usize * PAGE_SIZE,
        );
        let run = FrozenRun::from_pages(id, data[a..b].to_vec()).map_err(|e| corrupt(path, e))?;
        runs.push(run);
        next = first + pages;
    }
    if next != total_pages {
        return Err(corrupt(path, "pages outside every run"));
    }
    Ok(runs)
}
