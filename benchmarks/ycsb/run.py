#!/usr/bin/env python3
"""Runs the YCSB core workloads A to F on Gluon and on RocksDB, and prints the tables; README.md explains them."""
import argparse, hashlib, json, os, shutil, signal, statistics, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = {
    'compressed': {'gluon': 'Gluon', 'rocksdb-lz4': 'RocksDB LZ4', 'rocksdb-zstd': 'RocksDB ZSTD'},
    'plain': {'gluon-plain': 'Gluon', 'rocksdb-plain': 'RocksDB'},
}
TITLES = {'compressed': 'With compression', 'plain': 'Without compression'}
WORKLOADS = {  # what it does; operations of the warm-up and of the timed part, for 500,000 rows
    'A': ('50% read, 50% update', 50_000, 500_000),
    'B': ('95% read, 5% update', 60_000, 600_000),
    'C': ('read only', 60_000, 600_000),
    'D': ('95% read latest, 5% insert', 60_000, 600_000),
    'E': ('95% scan of 1 to 100 rows, 5% insert', 10_000, 100_000),
    'F': ('50% read, 50% read-modify-write', 40_000, 400_000),
}
THREADS = 8
SIZES = '64,64,256,4'  # MiB of memtable, table and first level; background threads
CHECK_ROWS, CHECK_SIZES = 8000, '1,1,4,4'
BYTES_PER_ROW = 6000  # of free disk: the stores of one set, the copy in use and what merges write


def build():
    """Compiles the program; returns its path."""
    command = ['cargo', 'build', '--release', '--locked', '--message-format=json-render-diagnostics']
    built = subprocess.run(command, cwd=HERE, stdout=subprocess.PIPE, text=True)
    if built.returncode:
        sys.exit('the build failed')
    for line in built.stdout.splitlines():
        path = json.loads(line).get('executable')
        if path:
            return path
    sys.exit('cargo names no program')


class Bench:
    def __init__(self, program, folder, rows, check):
        self.program, self.rows, self.sizes = program, rows, CHECK_SIZES if check else SIZES
        self.work = os.path.join(folder, 'work')  # stores and lists; deleted at the end
        os.mkdir(self.work)
        self.raw = open(os.path.join(self.work if check else folder, 'raw.txt'), 'w')  # a check leaves nothing

    def call(self, *args):
        """Runs the program once; returns the values of its line, if it prints one."""
        done = subprocess.run([self.program, *map(str, args)], capture_output=True, text=True)
        if done.returncode:
            sys.exit(f'failed: {" ".join(map(str, args))}\n{done.stderr[-3000:]}')
        self.log(done.stdout.rstrip('\n'))
        return dict(x.split('=', 1) for x in done.stdout.split() if '=' in x)

    def log(self, text):
        if text:
            print(text, file=self.raw, flush=True)

    def path(self, name):
        return os.path.join(self.work, name)

    def load(self, engines):
        self.call('prep', self.rows, self.work)
        loaded = {}
        for e in engines:
            print(f'loading {e}', flush=True)
            loaded[e] = self.call('load', e, self.sizes, self.rows, self.work, self.path(e))
            for name in os.listdir(self.path(e)):
                if is_table(name):
                    os.chmod(os.path.join(self.path(e), name), 0o444)
        self.hashes = self.hash(engines)
        return loaded

    def hash(self, engines):
        """The hash of every file of the loaded stores."""
        found = {}
        for e in engines:
            for name in sorted(os.listdir(self.path(e))):
                path = os.path.join(self.path(e), name)
                if name != 'LOCK' and os.path.isfile(path):
                    with open(path, 'rb') as f:
                        found[path] = hashlib.sha256(f.read()).hexdigest()
        return found

    def unchanged(self, engines):
        if self.hash(engines) != self.hashes:
            sys.exit('a run has changed a loaded store')

    def copy(self, engine):
        """A copy of a loaded store for one run. Its tables are hard links, for no engine changes a table."""
        source, copy = self.path(engine), self.path('copy')
        shutil.rmtree(copy, ignore_errors=True)
        os.mkdir(copy)
        for name in os.listdir(source):
            a, b = os.path.join(source, name), os.path.join(copy, name)
            if is_table(name):
                os.link(a, b)
            elif os.path.isdir(a):
                shutil.copytree(a, b)
            elif name != 'LOCK':
                shutil.copy2(a, b)
        return copy

    def draw(self, workload, r):
        """The list of operations of a round; its size follows the number of rows."""
        _, warm, timed = WORKLOADS[workload]
        warm, timed = (x * self.rows // 500_000 for x in (warm, timed))
        self.call('draw', workload, self.rows, warm, timed, 1000 * (r + 1) + ord(workload), self.work)

    def run(self, engine, threads, check):
        return self.call('run', engine, self.sizes, self.rows, self.work, self.copy(engine), threads, check)

    def forget(self, engines):
        for e in [*engines, 'copy']:
            shutil.rmtree(self.path(e), ignore_errors=True)


def is_table(name):
    return name.endswith(('.gtb', '.sst'))


def check(bench, engines):
    """Every returned row, with one thread against a model and with 8 threads against all valid versions."""
    bench.load(engines)
    for w in WORKLOADS:
        bench.draw(w, 7)
        for e in engines:
            for threads in (1, THREADS):
                bench.run(e, threads, 'check')
        print(f'workload {w}: every returned row is right', flush=True)
    bench.unchanged(engines)


def measure(bench, engines, rounds):
    """Every workload once with each engine in each round, in an order that changes."""
    engines, results = list(engines), {}
    loaded = bench.load(engines)
    for r in range(rounds):
        for i, w in enumerate(WORKLOADS):
            print(f'round {r + 1} of {rounds}, workload {w}', flush=True)
            bench.draw(w, r)
            k = (r + i) % len(engines)
            order = engines[k:] + engines[:k]
            if r % 2 and len(order) > 2:
                order.reverse()
            for e in order:
                bench.log(f'workload {w} round {r + 1}')
                results.setdefault((w, e), []).append(bench.run(e, THREADS, 'timed'))
        bench.unchanged(engines)
    return loaded, results


def rate(x):
    return f'{x / 1e3:,.0f}k' if x >= 1e5 else f'{x / 1e3:.1f}k'


def size(x):
    return f'{x / 1e6:,.0f} MB'


def cells(values, more, show):
    """The cells of a row: the first engine is Gluon, the others are compared with it. `more`: more is better."""
    ours, out = values[0], []
    for i, x in enumerate(values):
        cell = f'{show(statistics.median(x))} ({show(min(x))}..{show(max(x))})'
        if i:
            better = [a / b if more else b / a for a, b in zip(ours, x)]
            m = statistics.median(ours) / statistics.median(x)
            m = m if more else 1 / m
            word = 'win' if m > 1.03 and min(better) > 1 else 'LOSS' if m < 1 / 1.03 and max(better) < 1 else 'tie'
            cell += f', {m:.2f}x {word}'
        out.append(cell)
    return out


def tables(name, loaded, results):
    engines = SETS[name]

    def table(title, rows):
        head = ['', *engines.values()]
        lines = ['| ' + ' | '.join(x) + ' |' for x in [head, ['---'] * len(head), *rows]]
        return f'\n### {title}\n\n' + '\n'.join(lines) + '\n'

    def column(key, w):
        return [[float(v[key]) for v in results[w, e]] for e in engines]

    text = f'\n## {TITLES[name]}\n'
    rows = [[f'{w}: {what}', *cells(column('ops_s', w), True, rate)] for w, (what, _, _) in WORKLOADS.items()]
    text += table('Operations per second', rows)
    text += table('Peak memory of the process', [[w, *cells(column('peak_B', w), False, size)] for w in WORKLOADS])
    rows = [['loaded, after a full merge', *(size(int(loaded[e]['disk_B'])) for e in engines)]]
    rows += [[f'after {w}', *(size(statistics.median(x)) for x in column('disk_B', w))] for w in WORKLOADS]
    return text + table('Size on disk', rows)


def number(low, high):
    def parse(text):
        n = int(text)
        if not low <= n <= high:
            raise argparse.ArgumentTypeError(f'must be from {low} to {high}')
        return n
    return parse


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dir', required=True, help='where the data goes: a new or an empty folder')
    p.add_argument('--rows', type=number(10_000, 50_000_000), default=500_000, help='rows of 1.16 KB (default 500000)')
    p.add_argument('--rounds', type=number(1, 1000), default=5, help='rounds (default 5)')
    p.add_argument('--set', choices=[*SETS, 'all'], default='all', help='with compression, without, or both (default)')
    p.add_argument('--check', action='store_true', help='no times: check every returned row on 8,000 rows')
    a = p.parse_args()
    folder, rows = os.path.abspath(a.dir), CHECK_ROWS if a.check else a.rows
    if os.path.exists(folder) and (not os.path.isdir(folder) or os.listdir(folder)):
        sys.exit(f'{folder} is not an empty folder')
    program = build()
    os.makedirs(folder, exist_ok=True)
    if shutil.disk_usage(folder).free < rows * BYTES_PER_ROW:
        sys.exit(f'{folder} needs {rows * BYTES_PER_ROW / 1e9:.1f} GB of free space')
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    bench = Bench(program, folder, rows, a.check)
    report = ''
    try:
        for name in SETS if a.set == 'all' else [a.set]:
            print(f'{TITLES[name]}:', flush=True)
            if a.check:
                check(bench, SETS[name])
            else:
                report += tables(name, *measure(bench, SETS[name], a.rounds))
            bench.forget(SETS[name])
    finally:
        shutil.rmtree(bench.work)
    if a.check:
        print('all checks passed')
    else:
        with open(os.path.join(folder, 'report.md'), 'w') as f:
            f.write(report)
        print(report)


if __name__ == '__main__':
    main()
