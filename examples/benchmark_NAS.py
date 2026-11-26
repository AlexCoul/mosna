"""
Benchmark of the Neighbors Aggregation Statistics (NAS) computation.

Compares the execution time and memory usage of 4 conditions:

- ``edges_old``: the former edge-list implementation (network as an array of
  node ``pairs``, per-node loop scanning the edge list), copied verbatim from
  mosna commit 0bafb2d below, with the default mean and std statistics.
- ``csr_slow``: CSR adjacency matrix, per-node loop (``fast=False``), mean-std.
- ``csr_fast``: CSR adjacency matrix, vectorized kernels, mean-std.
- ``csr_fast_order_stats``: CSR adjacency matrix, vectorized kernels on
  order statistics, max-median-p90.

for neighborhood orders 1 and 2, on 2 grids:

- ``vars``: 10k nodes network, 10 to 10,000 variables per node.
- ``nodes``: 50 variables per node, 10 to 1,000,000 nodes.

Networks are Delaunay triangulations (tysserand) of uniform random 2D points,
built once per number of nodes and cached; node data are N(0, 1) float64.
Building networks and converting between representations is not timed.

Each configuration runs in its own child process, so it can be killed after
the timeout (15 min by default, status ``timeout``) or when its memory use
exceeds 80% of the RAM available at start (status ``memory_limit``); then the
larger sizes of the same series are not run (``skipped_after_timeout`` /
``skipped_after_memory_limit``). Peak memory is the peak RSS during the
aggregation call minus the RSS just before it, sampled every 50 ms and checked
against the final ``ru_maxrss``. Configurations faster than 10 s are run 3
times (median time, max peak memory).

The results table is rewritten after each configuration, and configurations
already in it are not run again (delete the csv file to start over).

Usage
-----
    python benchmark_NAS.py                       # full benchmark
    python benchmark_NAS.py --quick               # reduced grid, smoke test
    python benchmark_NAS.py --grid nodes --orders 1 --conditions csr_fast csr_slow
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

# single-threaded numerical libraries, for reproducible timings
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

CONDITIONS = {
    'edges_old': 'mean-std',
    'csr_slow': 'mean-std',
    'csr_fast': 'mean-std',
    'csr_fast_order_stats': 'max-median-p90',
}
GRIDS = {
    'vars': {'n_nodes': [10_000],
             'n_vars': [10, 30, 100, 300, 1000, 3000, 10000]},
    'nodes': {'n_nodes': [10, 30, 100, 300, 1000, 3000, 10_000, 30_000, 100_000,
                          300_000, 1_000_000],
              'n_vars': [50]},
}
QUICK_GRIDS = {
    'vars': {'n_nodes': [2_000], 'n_vars': [10, 100]},
    'nodes': {'n_nodes': [10, 300, 3000], 'n_vars': [20]},
}
COLUMNS = ['condition', 'stats', 'grid', 'order', 'n_nodes', 'n_vars', 'n_edges',
           'nnz_Nk', 'status', 'time_s', 'peak_mem_mb', 'n_repeats', 'error_msg']
SAMPLING_PERIOD = 0.05
REPEAT_BELOW_S = 10
N_REPEATS = 3


# ---------------------------------------------------------------------------
# Former edge-list implementation, verbatim from mosna commit 0bafb2d
# (mosna/mosna.py, docstrings shortened)
# ---------------------------------------------------------------------------

def neighbors(pairs, n):
    """
    Return the list of neighbors of a node in a network defined
    by edges between pairs of nodes.
    """

    left_neigh = pairs[pairs[:,1] == n, 0]
    right_neigh = pairs[pairs[:,0] == n, 1]
    neigh = np.hstack( (left_neigh, right_neigh) ).flatten()

    return neigh

def neighbors_k_order(pairs, n, order):
    """
    Return the list of up the kth neighbors of a node
    in a network defined by edges between pairs of nodes
    """

    # all_neigh stores all the unique neighbors and their oder
    all_neigh = [[np.array([n]), 0]]
    unique_neigh = np.array([n])

    for k in range(order):
        # detected neighbor nodes at the previous order
        last_neigh = all_neigh[k][0]
        k_neigh = []
        for node in last_neigh:
            # aggregate arrays of neighbors for each previous order neighbor
            neigh = np.unique(neighbors(pairs, node))
            k_neigh.append(neigh)
        # aggregate all unique kth order neighbors
        if len(k_neigh) > 0:
            k_unique_neigh = np.unique(np.concatenate(k_neigh, axis=0))
            # select the kth order neighbors that have never been detected in previous orders
            keep_neigh = np.in1d(k_unique_neigh, unique_neigh, invert=True)
            k_unique_neigh = k_unique_neigh[keep_neigh]
            # register the kth order unique neighbors along with their order
            all_neigh.append([k_unique_neigh, k+1])
            # update array of unique detected neighbors
            unique_neigh = np.concatenate([unique_neigh, k_unique_neigh], axis=0)
        else:
            break

    return all_neigh

def flatten_neighbors(all_neigh):
    """
    Convert the list of neighbors 1D arrays with their order into
    a single 1D array of neighbors.
    """

    list_neigh = []
    for neigh, order in all_neigh:
        list_neigh.append(neigh)
    flat_neigh = np.concatenate(list_neigh, axis=0)

    return flat_neigh

def make_features_NAS_old(X, pairs, order=1, var_names=None, stat_funcs='default', stat_names='default', var_sep=' '):
    """
    Compute the statistics on aggregated variables across
    the k order neighbors of each node in a network.
    """

    nb_obs = X.shape[0]
    nb_var = X.shape[1]
    if stat_funcs == 'default':
        stat_funcs = [np.mean, np.std]
    elif not hasattr(stat_funcs, '__iter__'):
        # check if a single function has been passed
        stat_funcs = [stat_funcs]
    if stat_names == 'default':
        stat_names = ['mean', 'std']
    elif isinstance(stat_names, str):
        if '-' in stat_names:
            stat_names = stat_names.split('-')
        else:
            stat_names = [stat_names]
    nb_funcs = len(stat_funcs)
    nas = np.zeros((nb_obs, nb_var*nb_funcs))

    # check if other info as source and target are in pairs and clean array
    if pairs.shape[1] > 2:
        print("Trimmimg additonnal columns in `pairs`")
        pairs = pairs[:, :2].astype(int)

    for i in range(nb_obs):
        all_neigh = neighbors_k_order(pairs, n=i, order=order)
        neigh = flatten_neighbors(all_neigh)
        for j, (stat_func, stat_name) in enumerate(zip(stat_funcs, stat_names)):
            nas[i, j*nb_var : (j+1)*nb_var] = stat_func(X[neigh,:], axis=0)

    if var_names is None:
        var_names = [str(i) for i in range(nb_var)]
    columns = []
    for stat_name in stat_names:
        stat_str = var_sep + stat_name
        columns = columns + [var + stat_str for var in var_names]
    nas = pd.DataFrame(data=nas, columns=columns)

    return nas


# ---------------------------------------------------------------------------
# Memory measurement helpers (Linux)
# ---------------------------------------------------------------------------

def rss_bytes(pid='self'):
    """Current resident set size of a process, from /proc."""
    with open(f'/proc/{pid}/statm') as f:
        return int(f.read().split()[1]) * os.sysconf('SC_PAGE_SIZE')


def max_rss_bytes():
    """High-water mark of the resident set size of this process."""
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def mem_available_bytes():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable:'):
                return int(line.split()[1]) * 1024
    raise RuntimeError('MemAvailable not found in /proc/meminfo')


class PeakSampler:
    """Sample the RSS of this process in a background thread."""

    def __init__(self, period=SAMPLING_PERIOD):
        self.period = period
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self._stop.is_set():
            self.peak = max(self.peak, rss_bytes())
            time.sleep(self.period)

    def __enter__(self):
        self.peak = rss_bytes()
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, rss_bytes())


# ---------------------------------------------------------------------------
# Networks
# ---------------------------------------------------------------------------

def network_path(cache_dir, n_nodes):
    return Path(cache_dir) / f'edges_delaunay_n-{n_nodes}.npz'


def get_network(cache_dir, n_nodes, seed=0):
    """Delaunay network of uniform random points, cached as a sparse .npz."""
    from tysserand import tysserand as ty
    path = network_path(cache_dir, n_nodes)
    if path.exists():
        return ty.load_network(path)
    coords = np.random.default_rng(seed).random((n_nodes, 2))
    A = ty.build_delaunay(coords)
    path.parent.mkdir(parents=True, exist_ok=True)
    ty.save_network(A, path)
    return A


def neighborhood_nnz(A, order):
    """Number of non-zeros of the neighborhood matrix (A + I)^order."""
    from scipy.sparse import csr_matrix, eye
    A = csr_matrix(A)
    N = (eye(A.shape[0], dtype=bool, format='csr') + A.astype(bool)).astype(bool)
    Nk = N
    for _ in range(order - 1):
        Nk = (Nk @ N).astype(bool)
    return int(Nk.nnz)


# ---------------------------------------------------------------------------
# Child process: run one configuration
# ---------------------------------------------------------------------------

def emit(**kwargs):
    print(json.dumps(kwargs), flush=True)


def worker(args):
    import warnings
    warnings.simplefilter('ignore')
    from scipy.sparse import triu
    from mosna import mosna as mm

    A = get_network(args.cache_dir, args.n_nodes)
    n_edges = int(A.nnz // 2)
    nnz_Nk = neighborhood_nnz(A, args.order)
    X = np.random.default_rng(1).normal(size=(args.n_nodes, args.n_vars))
    stats_str = CONDITIONS[args.condition]

    if args.condition == 'edges_old':
        pairs = np.vstack(triu(A, k=1).nonzero()).T
        func_stats = {'mean-std': 'default'}[stats_str]

        def run():
            return make_features_NAS_old(X, pairs, order=args.order, stat_funcs=func_stats)
    else:
        fast = args.condition != 'csr_slow'

        def run():
            return mm.make_features_NAS(X, A, order=args.order, stat_funcs=stats_str, fast=fast)

    times, peaks = [], []
    emit(event='start', n_edges=n_edges, nnz_Nk=nnz_Nk)
    while True:
        base_rss = rss_bytes()
        base_max = max_rss_bytes()
        with PeakSampler() as sampler:
            t0 = time.perf_counter()
            res = run()
            t = time.perf_counter() - t0
        peak = sampler.peak
        end_max = max_rss_bytes()
        if end_max > base_max:
            # the high-water mark rose during the call
            peak = max(peak, end_max)
        del res
        times.append(t)
        peaks.append(max(peak - base_rss, 0))
        if t >= REPEAT_BELOW_S or len(times) >= N_REPEATS:
            break
    emit(event='done', time_s=float(np.median(times)),
         peak_mem_mb=float(max(peaks) / 2 ** 20), n_repeats=len(times))


# ---------------------------------------------------------------------------
# Parent process: orchestrate configurations
# ---------------------------------------------------------------------------

def run_config(cond, order, n_nodes, n_vars, cache_dir, timeout, mem_limit):
    """Run one configuration in a child process, enforcing time and memory limits."""
    cmd = [sys.executable, str(Path(__file__).resolve()), '--worker',
           '--condition', cond, '--order', str(order), '--n-nodes', str(n_nodes),
           '--n-vars', str(n_vars), '--cache-dir', str(cache_dir)]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    events = []
    reader = threading.Thread(
        target=lambda: [events.append(json.loads(l)) for l in proc.stdout if l.startswith('{')],
        daemon=True)
    reader.start()
    stderr = []
    err_reader = threading.Thread(target=lambda: stderr.extend(proc.stderr), daemon=True)
    err_reader.start()

    out = {'n_edges': np.nan, 'nnz_Nk': np.nan, 'time_s': np.nan, 'peak_mem_mb': np.nan,
           'n_repeats': 0, 'error_msg': ''}
    t_start = None
    status = None
    while proc.poll() is None:
        time.sleep(SAMPLING_PERIOD)
        if t_start is None and any(e['event'] == 'start' for e in events):
            t_start = time.monotonic()
        try:
            rss = rss_bytes(proc.pid)
        except (FileNotFoundError, ProcessLookupError, IndexError):
            continue
        if rss > mem_limit:
            status = 'memory_limit'
        elif t_start is not None and time.monotonic() - t_start > timeout:
            status = 'timeout'
        if status is not None:
            proc.kill()
            break
    proc.wait()
    reader.join(timeout=5)
    err_reader.join(timeout=5)
    for e in events:
        if e['event'] == 'start':
            out.update(n_edges=e['n_edges'], nnz_Nk=e['nnz_Nk'])
        elif e['event'] == 'done':
            out.update(time_s=e['time_s'], peak_mem_mb=e['peak_mem_mb'], n_repeats=e['n_repeats'])
    if status == 'timeout':
        out['time_s'] = float(timeout)
        out['error_msg'] = f'aborted after {timeout} s'
    elif status == 'memory_limit':
        out['error_msg'] = f'RSS above {mem_limit / 2 ** 30:.1f} GB'
    elif proc.returncode != 0 or not any(e['event'] == 'done' for e in events):
        status = 'error'
        out['error_msg'] = ''.join(stderr)[-500:].strip().replace('\n', ' | ')
    else:
        status = 'ok'
    out['status'] = status
    return out


def series_configs(grid, grids):
    g = grids[grid]
    if grid == 'vars':
        return [(g['n_nodes'][0], v) for v in g['n_vars']]
    return [(n, g['n_vars'][0]) for n in g['n_nodes']]


def main(args):
    grids = QUICK_GRIDS if args.quick else GRIDS
    out_path = Path(args.out)
    cache_dir = Path(args.cache_dir)
    mem_limit = args.mem_fraction * mem_available_bytes()
    print(f"memory limit per configuration: {mem_limit / 2 ** 30:.1f} GB, timeout: {args.timeout} s")

    if out_path.exists():
        results = pd.read_csv(out_path).to_dict('records')
    else:
        results = []
    done = {(r['condition'], r['grid'], int(r['order']), int(r['n_nodes']), int(r['n_vars']))
            for r in results}

    # build all networks first (not timed)
    for grid in args.grid:
        for n_nodes, _ in series_configs(grid, grids):
            if not network_path(cache_dir, n_nodes).exists():
                print(f"building network with {n_nodes} nodes", flush=True)
                get_network(cache_dir, n_nodes)

    for grid in args.grid:
        for order in args.orders:
            for cond in args.conditions:
                skip_status = None
                for n_nodes, n_vars in series_configs(grid, grids):
                    key = (cond, grid, order, n_nodes, n_vars)
                    if key in done:
                        prev = [r for r in results if (r['condition'], r['grid'], int(r['order']),
                                int(r['n_nodes']), int(r['n_vars'])) == key][-1]
                        if prev['status'] in ('timeout', 'memory_limit'):
                            skip_status = f"skipped_after_{prev['status']}"
                        elif str(prev['status']).startswith('skipped_after_'):
                            skip_status = prev['status']
                        continue
                    row = {'condition': cond, 'stats': CONDITIONS[cond], 'grid': grid,
                           'order': order, 'n_nodes': n_nodes, 'n_vars': n_vars}
                    if skip_status is not None:
                        row.update(status=skip_status, n_edges=np.nan, nnz_Nk=np.nan,
                                   time_s=np.nan, peak_mem_mb=np.nan, n_repeats=0, error_msg='')
                    else:
                        print(f"[{time.strftime('%H:%M:%S')}] {grid} order={order} {cond} "
                              f"n_nodes={n_nodes} n_vars={n_vars} ...", end=' ', flush=True)
                        row.update(run_config(cond, order, n_nodes, n_vars, cache_dir,
                                              args.timeout, mem_limit))
                        print(f"{row['status']} {row['time_s']:.3g} s {row['peak_mem_mb']:.4g} MB",
                              flush=True)
                        if row['status'] in ('timeout', 'memory_limit'):
                            skip_status = f"skipped_after_{row['status']}"
                    results.append(row)
                    done.add(key)
                    pd.DataFrame(results)[COLUMNS].to_csv(out_path, index=False)
    print(f"results saved in {out_path}")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--grid', nargs='+', default=['vars', 'nodes'], choices=list(GRIDS))
    p.add_argument('--orders', nargs='+', type=int, default=[1, 2])
    p.add_argument('--conditions', nargs='+', default=list(CONDITIONS), choices=list(CONDITIONS))
    p.add_argument('--timeout', type=float, default=15 * 60, help='seconds per configuration')
    p.add_argument('--mem-fraction', type=float, default=0.8,
                   help='kill a configuration above this fraction of the RAM available at start')
    p.add_argument('--out', default=str(HERE / 'benchmark_NAS_results.csv'))
    p.add_argument('--cache-dir', default=str(Path.home() / '.cache' / 'mosna_benchmark_NAS'),
                   help='directory where generated networks are cached')
    p.add_argument('--quick', action='store_true', help='reduced grid, for smoke tests')
    # child process arguments
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    p.add_argument('--condition', help=argparse.SUPPRESS)
    p.add_argument('--order', type=int, help=argparse.SUPPRESS)
    p.add_argument('--n-nodes', type=int, help=argparse.SUPPRESS)
    p.add_argument('--n-vars', type=int, help=argparse.SUPPRESS)
    return p.parse_args()


if __name__ == '__main__':
    args = parse_args()
    if args.worker:
        worker(args)
    else:
        main(args)
