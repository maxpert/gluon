//! `gluon-soak`: hours of mixed work on one store, or hundreds of `kill -9`,
//! with every read checked (slice TST-4). See the crate's `README.md`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

mod hook_fs;
mod kill;
mod model;
mod run;

const USAGE: &str = "\
gluon-soak run  --dir DIR [options]   mixed work on one store, every read checked
gluon-soak kill --dir DIR [options]   a writing process, killed again and again

DIR must be missing or empty; everything is written below it. After a pass
the store is deleted (--keep keeps it), after a failure it is always kept.

Both:
  --seed N             all randomness but thread timing (default: drawn, printed)
  --live SIZE          live keys and values (run: 1536M, kill: 256M)
  --write-rate SIZE    user bytes a second, all writers (run: 8M, kill: 128M)
  --max-disk SIZE      stop cleanly above this, checkpoints included (6900M)
  --min-free SIZE      stop cleanly when the file system has less free (512M)
run:
  --duration T         after the load (4h)
  --read-rate N        operations a second of each of the 2 readers (2000)
  --operator-every T   mean time between checkpoint, verify and reopen (45s)
  --max-hold T         the longest a snapshot is held (2m)
  --sample T           between two samples (1s)
  --report T           between two lines of JSON (60s)
  --window T           the second window of the run is compared with the last
                       one; needs three (1h)
  --max-growth P       percent, of memory, descriptors, threads, disk (5)
  --max-memory-growth P  percent, of memory alone (--max-growth)
  --max-slowdown P     percent, of write amplification and p99 latency (25)
  --p99-floor T        a p99 that grew by less than this passes (0s)
  --max-wait T         the longest one write may take (10s)
  --hang T             an operation that takes this long ends the run (2m)
kill:
  --kills N            (200)
  --min-delay T, --max-delay T   from start to kill (100ms, 3s)

Sizes take K, M, G (1024); times ms, s, m, h.
Exit: 0 passed, 1 a check failed, 2 usage, 3 stopped for lack of disk space.";

/// The command line: `--name value` pairs and flags.
#[derive(Debug)]
pub struct Opts {
    pub dir: PathBuf,
    pub seed: u64,
    values: BTreeMap<String, String>,
    pub keep: bool,
    /// A planted fault, for the tool's own tests.
    pub plant: String,
}

const NAMES: [&str; 24] = [
    "max-memory-growth",
    "live",
    "write-rate",
    "max-disk",
    "min-free",
    "duration",
    "read-rate",
    "operator-every",
    "max-hold",
    "sample",
    "report",
    "window",
    "max-growth",
    "max-slowdown",
    "p99-floor",
    "max-wait",
    "hang",
    "kills",
    "min-delay",
    "max-delay",
    // Between the parent and the child of `kill`.
    "from",
    "sync",
    "stop-at",
    "mode",
];

impl Opts {
    fn parse(args: &[String]) -> Result<Opts, String> {
        let mut o = Opts {
            dir: PathBuf::new(),
            seed: std::process::id().into(),
            values: BTreeMap::new(),
            keep: false,
            plant: String::new(),
        };
        if let Ok(t) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            o.seed ^= model::mix(t.as_nanos() as u64) >> 16;
        }
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let name = a.strip_prefix("--").ok_or(format!("unexpected {a}"))?;
            if name == "keep" {
                o.keep = true;
                continue;
            }
            let v = it.next().ok_or(format!("--{name} needs a value"))?.clone();
            match name {
                "dir" => o.dir = PathBuf::from(v),
                "seed" => o.seed = v.parse().map_err(|_| format!("--seed {v}"))?,
                "plant" => o.plant = v,
                n if NAMES.contains(&n) => {
                    o.values.insert(n.to_owned(), v);
                }
                _ => return Err(format!("unknown option --{name}")),
            }
        }
        if o.dir.as_os_str().is_empty() {
            return Err("--dir is needed".into());
        }
        Ok(o)
    }

    pub fn text<'a>(&'a self, name: &str, default: &'a str) -> &'a str {
        debug_assert!(NAMES.contains(&name), "{name}");
        self.values.get(name).map_or(default, String::as_str)
    }
    fn get<T>(
        &self,
        name: &str,
        default: &str,
        f: impl Fn(&str) -> Option<T>,
    ) -> Result<T, String> {
        let v = self.text(name, default);
        f(v).ok_or_else(|| format!("--{name}: cannot read {v:?}"))
    }
    pub fn size(&self, name: &str, default: &str) -> Result<u64, String> {
        self.get(name, default, |v| {
            let (n, by) = match v.as_bytes().last()? {
                b'K' => (&v[..v.len() - 1], 1 << 10),
                b'M' => (&v[..v.len() - 1], 1 << 20),
                b'G' => (&v[..v.len() - 1], 1 << 30),
                _ => (v, 1),
            };
            n.parse::<u64>().ok()?.checked_mul(by)
        })
    }
    pub fn time(&self, name: &str, default: &str) -> Result<Duration, String> {
        self.get(name, default, |v| {
            let at = v.find(|c: char| !c.is_ascii_digit() && c != '.')?;
            let unit = match &v[at..] {
                "ms" => 0.001,
                "s" => 1.0,
                "m" => 60.0,
                "h" => 3600.0,
                _ => return None,
            };
            Duration::try_from_secs_f64(v[..at].parse::<f64>().ok()? * unit).ok()
        })
    }
    pub fn number(&self, name: &str, default: &str) -> Result<f64, String> {
        self.get(name, default, |v| {
            v.parse().ok().filter(|n: &f64| *n >= 0.0)
        })
    }
}

/// How a run ended.
#[derive(Debug)]
pub enum End {
    Passed,
    /// Checks that failed, each `name: detail`.
    Failed(Vec<String>),
    /// Not a verdict on the store.
    NoSpace(String),
}

/// The bytes of the files below `dir`, each file counted once however many
/// names it has (a checkpoint's tables are hard links). A file that goes
/// away meanwhile is skipped.
pub fn disk_bytes(dir: &Path) -> u64 {
    use std::os::unix::fs::MetadataExt;
    let mut seen = std::collections::BTreeSet::new();
    let mut dirs = vec![dir.to_path_buf()];
    let mut total = 0;
    while let Some(d) = dirs.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in entries.flatten() {
            let Ok(md) = e.metadata() else { continue };
            if md.is_dir() {
                dirs.push(e.path());
            } else if seen.insert((md.dev(), md.ino())) {
                total += md.blocks() * 512;
            }
        }
    }
    total
}

/// Why there is too little room to go on, if there is.
pub fn no_room(dir: &Path, max: u64, min_free: u64) -> Option<String> {
    let used = disk_bytes(dir);
    if used > max {
        return Some(format!("{used} bytes on disk, --max-disk is {max}"));
    }
    let free = gluon_bench::process::free_disk_bytes(dir)?;
    (free < min_free).then(|| format!("{free} bytes free on disk, --min-free is {min_free}"))
}

/// The two smallest things a planted fault does to a file: flips one bit in
/// the middle of a table of `store` (the biggest one, whose middle is data).
pub fn flip_table_bit(store: &Path) -> std::io::Result<PathBuf> {
    use std::os::unix::fs::FileExt;
    let mut tables: Vec<(u64, PathBuf)> = std::fs::read_dir(store)?
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "gtb"))
        .filter_map(|e| Some((e.metadata().ok()?.len(), e.path())))
        .collect();
    tables.sort();
    let (len, path) = tables.pop().ok_or(std::io::ErrorKind::NotFound)?;
    let f = std::fs::File::options()
        .read(true)
        .write(true)
        .open(&path)?;
    let mut b = [0u8; 1];
    let at = len / 4096 / 3 * 4096 + 100;
    f.read_exact_at(&mut b, at)?;
    f.write_all_at(&[b[0] ^ 4], at)?;
    Ok(path)
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = |why: &str| {
        eprintln!("{why}\n\n{USAGE}");
        ExitCode::from(2)
    };
    let Some(cmd) = args.first() else {
        return usage("no command");
    };
    if matches!(cmd.as_str(), "help" | "--help" | "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let opts = match Opts::parse(&args[1..]) {
        Ok(o) => o,
        Err(why) => return usage(&why),
    };
    // The tables' limit of open files follows this one, as in gluon-bench.
    if let Err(e) = gluon_sys::raise_nofile_limit() {
        eprintln!("gluon-soak: the limit of open files stays as it is: {e}");
    }
    if cmd == "kill-child" {
        return kill::child(&opts);
    }
    let start = std::time::Instant::now();
    let entries = std::fs::read_dir(&opts.dir).map_or(0, Iterator::count);
    if entries > 0 {
        return usage(&format!("{} is not empty", opts.dir.display()));
    }
    if let Err(e) = std::fs::create_dir_all(&opts.dir) {
        return usage(&format!("{}: {e}", opts.dir.display()));
    }
    println!(
        "gluon-soak {cmd}: seed {}, in {}",
        opts.seed,
        opts.dir.display()
    );
    let end = match cmd.as_str() {
        "run" => run::run(&opts),
        "kill" => kill::kill(&opts),
        _ => return usage(&format!("unknown command {cmd}")),
    };
    match end {
        Err(why) => usage(&why),
        Ok(End::Passed) => {
            if !opts.keep {
                for d in ["store", "checkpoint"] {
                    let _ = std::fs::remove_dir_all(opts.dir.join(d));
                }
            }
            println!("passed after {:.0?}, seed {}", start.elapsed(), opts.seed);
            ExitCode::SUCCESS
        }
        Ok(End::Failed(why)) => {
            for w in why {
                println!("FAILED {w}");
            }
            println!(
                "failed after {:.1?}, seed {}, store kept in {}",
                start.elapsed(),
                opts.seed,
                opts.dir.display()
            );
            ExitCode::FAILURE
        }
        Ok(End::NoSpace(why)) => {
            println!("stopped after {:.0?}: {why}", start.elapsed());
            ExitCode::from(3)
        }
    }
}
