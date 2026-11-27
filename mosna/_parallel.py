"""
Parallel computations over networks or permutations (joblib loky), with
the number of workers capped by CPUs, tasks and available memory.
"""

import re
from multiprocessing import cpu_count

import numpy as np
from joblib import Parallel, delayed
from tqdm import tqdm


def _available_memory():
    """Memory available for new processes, in bytes."""
    try:
        import psutil

        return psutil.virtual_memory().available
    except ImportError:
        try:
            with open('/proc/meminfo') as f:
                for line in f:
                    if line.startswith('MemAvailable:'):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
    return None


def _parse_memory(memory):
    """Parse a memory size given as bytes or as a string like '4GB', '512 MB'."""
    if isinstance(memory, (int, float)):
        return float(memory)
    m = re.fullmatch(r'\s*([0-9.]+)\s*([kmgt]?i?b?)\s*', str(memory).lower())
    if m is None:
        raise ValueError(f"cannot parse memory size {memory!r}, use e.g. '4GB'")
    unit = m.group(2).rstrip('b').rstrip('i')
    return float(m.group(1)) * 1024 ** ' kmgt'.index(unit or ' ')


#: default memory budget of one worker process, used to cap the number of
#: workers of parallel computations when ``memory_limit='auto'``
WORKER_MEMORY_DEFAULT = '2GB'


def _n_parallel_workers(parallel, n_tasks, memory_limit='auto'):
    """
    Number of worker processes used to run ``n_tasks`` independent tasks.

    Parameters
    ----------
    parallel : bool, int or str
        False (or 0, 1): no parallelization. An int: maximum number of workers.
        'max' or 'max-1': all CPUs, or all CPUs but one.
    n_tasks : int
        Number of tasks, more workers than tasks would be idle.
    memory_limit : str or float, 'auto'
        Memory needed by one worker, as bytes or a string like '4GB'. The
        number of workers is capped so that they fit in the available memory.
        'auto' (or the legacy 'max') uses ``WORKER_MEMORY_DEFAULT``, None
        disables the cap.

    Returns
    -------
    n_workers : int
        Number of workers, 1 meaning sequential computation.
    """
    if parallel is False or parallel is None:
        return 1
    nb_cores = cpu_count()
    if parallel is True or parallel == 'max':
        n = nb_cores
    elif parallel == 'max-1':
        n = nb_cores - 1
    elif isinstance(parallel, (int, np.integer)):
        n = min(int(parallel), nb_cores)
    else:
        raise ValueError(f"`parallel` must be a bool, an int, 'max' or 'max-1', got {parallel!r}")
    n = min(n, n_tasks)
    if memory_limit is not None and n > 1:
        if memory_limit in ('auto', 'max'):
            memory_limit = WORKER_MEMORY_DEFAULT
        available = _available_memory()
        if available is not None:
            n = min(n, int(0.9 * available // _parse_memory(memory_limit)))
    return max(1, n)


def _parallel_map(func, tasks, n_workers, desc=None, verbose=0, total=None):
    """
    Return ``[func(*args) for args in tasks]``, computed by ``n_workers`` processes.

    ``tasks`` yields tuples of positional arguments. It can be a generator: it
    is consumed lazily, so tasks' data is only created a few tasks ahead of
    the workers.

    Workers are joblib's loky processes: unlike dask's or multiprocessing's
    spawned workers they don't re-execute the calling script, so scripts don't
    need an ``if __name__ == '__main__':`` guard, results are collected
    directly by the calling process, and the number of BLAS / OpenMP threads
    of each worker is limited to avoid over-subscription.
    """
    if verbose > 0:
        tasks = tqdm(tasks, desc=desc, total=total)
    if n_workers <= 1:
        return [func(*args) for args in tasks]
    return Parallel(n_jobs=n_workers, backend='loky')(delayed(func)(*args) for args in tasks)


def _call_with_kwarg(func, key, value):
    """``func(**{key: value})``, to map a partial function over a keyword argument."""
    return func(**{key: value})
