//! Flush (design 03 §2.3): a frozen run's pages to a file, unchanged.

use std::io;
use std::path::Path;

use gluon_storage::fs::Fs;

use super::FrozenRun;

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
