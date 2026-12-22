# gluon-bench

The benchmark harness (`gluon-bench`, see `src/lib.rs`) and the soak tool
(`gluon-soak`).

## gluon-soak

Hours of mixed work on one store, or hundreds of `kill -9`, with every read
checked. It uses the real file system and `Options::default()`, and writes only
below `--dir`, which must be missing or empty.

```sh
cargo build --release -p gluon-bench --bin gluon-soak
gluon-soak run  --dir /path/to/new/dir            # 4 hours
gluon-soak kill --dir /path/to/new/dir            # 200 kills
gluon-soak help                                   # every limit, with its default
```

Give it 8 GB of disk. It stops by itself (exit 3) above `--max-disk` or when
less than `--min-free` is left. All randomness but the timing of threads comes
from the seed it prints; `--seed` sets it.

**`run`**: 2 writers at a fixed rate, 2 readers, a scanner that holds snapshots
for up to 2 minutes, and an operator that makes and compares checkpoints, runs
`Db::verify`, and closes and reopens the store. One line of JSON a minute. Read
these first:

- `writer_behind_ms`: how far the writers fell behind their rate. The rate is
  fixed, so a slower store shows here first.
- `stalls`, `stall_ms`: writers that waited for a flush or a compaction, since
  the load.
- `rss`, `disk`, `fds` (without those of tables), `threads`, `write_amp`,
  `latency`: what the end compares, the second `--window` with the last one.

**`kill`**: a child writes and is killed, at a random time or at a chosen step
of a flush, a compaction, a log rollover, a checkpoint or an open. The parent
then checks that every acknowledged write is there (with `sync_writes` off too:
a killed process loses nothing it acknowledged, only a power loss may), that no
batch is there in part, and that `Db::verify` is clean.

### What a failure means

Exit 1, and a line `FAILED <check>: <detail>`. The store is kept.

| Check | Meaning |
|---|---|
| `wrong value`, `stale value`, `lost value`, `deleted key came back`, `value nobody wrote`, `unknown key`, `order` | A read returned what no reader may see. The rule is at the top of `src/bin/gluon-soak/model.rs`. |
| `torn batch`, `gap in a view`, `snapshot changed` | One snapshot, iterator, `multi_get` or checkpoint is not a single moment of the store. |
| `corruption`, `dirty verify`, `lost files`, `background error`, `store error` | The store found damage, or failed. |
| `checkpoint differs` | A checkpoint is not a complete copy. |
| `acknowledged write lost`, `damaged log` | `kill` only: a killed process lost what it had acknowledged. |
| `hang`, `long write` | An operation took longer than `--hang` or `--max-wait`. |
| `memory share`, `left behind`, `... growth`, `p99 of ...` | A leak, or a store that gets slower. |
| `tool` | A bug of the tool, not a verdict on the store. |

For all but the last two rows, keep the directory and run `gluon-fsck` on a
copy of the store. `p99 of ...` compares latencies hours apart, so other work
on the machine can cause it. With a `--window` of minutes, `disk growth` can
fire on a healthy store: the load leaves no old versions and no deleted keys,
and both build up at first.

Every check is shown to fire on a planted fault in `tests/soak.rs`.
